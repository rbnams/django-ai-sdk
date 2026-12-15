from __future__ import annotations

from django.contrib import admin

from django_ai_sdk.skills.models import StoredSkill


@admin.register(StoredSkill)
class StoredSkillAdmin(admin.ModelAdmin):
    list_display = ["name", "enabled", "updated_at"]
    list_filter = ["enabled"]
    search_fields = ["name", "description"]
