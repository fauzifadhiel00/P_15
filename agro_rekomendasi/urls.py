"""
Konfigurasi URL Utama Proyek Agro Rekomendasi
"""

from django.contrib import admin
from django.urls import include, path

urlpatterns = [
    path("admin/", admin.site.urls),
    path("", include("tanaman.urls")),
]
