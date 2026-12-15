from __future__ import annotations

from typing import TYPE_CHECKING, Any

from django_ai_sdk.errors import UserError
from django_ai_sdk.skills.conf import SKILLS_APP, get_skill_registry, is_installed

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from django.contrib.auth.base_user import AbstractBaseUser
    from django.contrib.auth.models import AnonymousUser

    from django_ai_sdk.agents.models import AgentSettings
    from django_ai_sdk.skills.definitions import Skill


async def aget_skill_keys(agent: AgentSettings) -> list[str]:
    """The AI_SDK_SKILLS keys this runtime agent picks; none without the skills app."""
    if not is_installed():
        return []
    from django_ai_sdk.skills.models import AgentSkills

    keys = (
        await AgentSkills.objects.filter(agent=agent).values_list("skill_keys", flat=True).afirst()
    )
    return list(keys or [])


def get_skill_keys(agent: AgentSettings) -> list[str]:
    if not is_installed():
        return []
    from django_ai_sdk.skills.models import AgentSkills

    keys = AgentSkills.objects.filter(agent=agent).values_list("skill_keys", flat=True).first()
    return list(keys or [])


async def aget_skill_keys_by_agent(agent_ids: Iterable[Any]) -> dict[Any, list[str]]:
    if not is_installed():
        return {}
    from django_ai_sdk.skills.models import AgentSkills

    rows = AgentSkills.objects.filter(agent_id__in=list(agent_ids))
    return {
        agent_id: list(keys) async for agent_id, keys in rows.values_list("agent_id", "skill_keys")
    }


def get_skill_keys_by_agent(agent_ids: Iterable[Any]) -> dict[Any, list[str]]:
    if not is_installed():
        return {}
    from django_ai_sdk.skills.models import AgentSkills

    rows = AgentSkills.objects.filter(agent_id__in=list(agent_ids))
    return {agent_id: list(keys) for agent_id, keys in rows.values_list("agent_id", "skill_keys")}


async def aget_skill_catalog() -> dict[str, str]:
    """What a runtime agent can pick: AI_SDK_SKILLS keys to their dotted path, then the
    names of everyone's enabled stored skills to "". AI_SDK_SKILLS wins a clash."""
    if not is_installed():
        return {}
    from django_ai_sdk.skills.models import StoredSkill

    catalog = get_skill_registry()
    stored = StoredSkill.objects.filter(owner__isnull=True, enabled=True)
    async for name in stored.values_list("name", flat=True):
        catalog.setdefault(name, "")
    return catalog


async def acheck_skill_keys(keys: Sequence[str], *, keep: Sequence[str] = ()) -> None:
    """Raises UserError for keys outside `keep` without the skills app or not in the catalog."""
    keys = [key for key in keys if key not in keep]
    if not keys:
        return
    if not is_installed():
        raise UserError(f"Skills need {SKILLS_APP!r} in INSTALLED_APPS.")
    catalog = await aget_skill_catalog()
    if unknown := [key for key in keys if key not in catalog]:
        raise UserError(
            f"Unknown skills: {', '.join(unknown)}. Pick keys from AI_SDK_SKILLS "
            "or the names of stored skills."
        )


async def aget_stored_skills(names: Sequence[str]) -> list[Skill]:
    """Everyone's enabled stored skills of these names, in that order."""
    if not names or not is_installed():
        return []
    from django_ai_sdk.skills.models import StoredSkill

    rows = StoredSkill.objects.filter(owner__isnull=True, enabled=True, name__in=list(names))
    found = {row.name: row async for row in rows}
    return [found[name].to_skill() for name in names if name in found]


async def aget_owned_skills(user: AbstractBaseUser | AnonymousUser | None) -> list[Skill]:
    """The enabled stored skills this user owns."""
    if user is None or not user.is_authenticated or not is_installed():
        return []
    from django_ai_sdk.skills.models import StoredSkill

    rows = StoredSkill.objects.filter(owner_id=user.pk, enabled=True)
    return [row.to_skill() async for row in rows]


async def aset_skill_keys(agent: AgentSettings, keys: Sequence[str]) -> None:
    """Stores the keys as they are: check them first with acheck_skill_keys."""
    if not is_installed():
        return
    from django_ai_sdk.skills.models import AgentSkills

    await AgentSkills.objects.aupdate_or_create(agent=agent, defaults={"skill_keys": list(keys)})


__all__ = [
    "acheck_skill_keys",
    "aget_owned_skills",
    "aget_skill_catalog",
    "aget_skill_keys",
    "aget_skill_keys_by_agent",
    "aget_stored_skills",
    "aset_skill_keys",
    "get_skill_keys",
    "get_skill_keys_by_agent",
]
