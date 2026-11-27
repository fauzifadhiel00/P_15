"""
Konfigurasi Routing URL Aplikasi Tanaman
"""

from django.urls import path

from tanaman import views

app_name = "tanaman"

urlpatterns = [
    path("", views.rekomendasi_view, name="rekomendasi"),
    path("evaluasi/", views.evaluasi_view, name="evaluasi"),
]
