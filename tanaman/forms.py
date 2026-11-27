"""
Formulir Input Analisis Tanah dan Iklim
=======================================
Mendukung Progressive Disclosure:
- Antarmuka utama berbasis kategori bahasa sehari-hari untuk pengguna awam.
- Panel lanjutan (accordion) berisi 7 input numerik presisi dengan validasi batas kewajaran.
"""

from django import forms


class AnalisisLahanForm(forms.Form):
    """Formulir analisis lahan dengan 7 parameter agroklimat."""

    KESUBURAN_CHOICES = [
        ("rendah", "Rendah (Lahan Kritis)"),
        ("sedang", "Sedang (Normal)"),
        ("tinggi", "Tinggi (Subur)"),
    ]
    SUHU_CHOICES = [
        ("sejuk", "Sejuk (< 22°C)"),
        ("hangat", "Hangat Normal (22 - 28°C)"),
        ("panas", "Panas (> 28°C)"),
    ]
    KELEMBAPAN_CHOICES = [
        ("kering", "Kering (< 50%)"),
        ("sedang", "Sedang (50 - 75%)"),
        ("lembap", "Lembap (> 75%)"),
    ]
    PH_CHOICES = [
        ("asam", "Asam (< 6.0)"),
        ("netral", "Netral (6.0 - 7.2)"),
        ("basa", "Basa (> 7.2)"),
    ]
    HUJAN_CHOICES = [
        ("kemarau", "Kemarau (< 100 mm)"),
        ("peralihan", "Peralihan (100 - 200 mm)"),
        ("hujan", "Musim Hujan (> 200 mm)"),
    ]

    nama_lahan = forms.CharField(
        max_length=120,
        label="Nama Lahan / Kelompok Tani",
        widget=forms.TextInput(attrs={
            "class": "form-control",
            "placeholder": "Contoh: Lahan Sawah Blok B",
        }),
    )

    # Pemilih kategori ramah awam (disinkronkan ke input numerik oleh JS)
    kategori_kesuburan = forms.ChoiceField(
        choices=KESUBURAN_CHOICES,
        initial="sedang",
        required=False,
        label="Tingkat Kesuburan Tanah (N, P, K)",
    )
    kategori_suhu = forms.ChoiceField(
        choices=SUHU_CHOICES,
        initial="hangat",
        required=False,
        label="Kondisi Suhu Udara",
    )
    kategori_kelembapan = forms.ChoiceField(
        choices=KELEMBAPAN_CHOICES,
        initial="sedang",
        required=False,
        label="Kelembapan Lingkungan",
    )
    kategori_ph = forms.ChoiceField(
        choices=PH_CHOICES,
        initial="netral",
        required=False,
        label="Tingkat Keasaman (pH)",
    )
    kategori_hujan = forms.ChoiceField(
        choices=HUJAN_CHOICES,
        initial="peralihan",
        required=False,
        label="Kondisi Curah Hujan / Musim",
    )

    # 7 parameter numerik asli (Mode Lanjutan / Uji Lab)
    nitrogen = forms.FloatField(
        min_value=0,
        max_value=200,
        initial=50,
        label="Nitrogen / N (mg/kg)",
        widget=forms.NumberInput(attrs={"class": "form-control", "step": "0.1", "min": "0", "max": "200"}),
    )
    fosfor = forms.FloatField(
        min_value=0,
        max_value=200,
        initial=50,
        label="Fosfor / P (mg/kg)",
        widget=forms.NumberInput(attrs={"class": "form-control", "step": "0.1", "min": "0", "max": "200"}),
    )
    kalium = forms.FloatField(
        min_value=0,
        max_value=250,
        initial=45,
        label="Kalium / K (mg/kg)",
        widget=forms.NumberInput(attrs={"class": "form-control", "step": "0.1", "min": "0", "max": "250"}),
    )
    suhu = forms.FloatField(
        min_value=5,
        max_value=50,
        initial=25.0,
        label="Suhu Udara (°C)",
        widget=forms.NumberInput(attrs={"class": "form-control", "step": "0.1", "min": "5", "max": "50"}),
    )
    kelembapan = forms.FloatField(
        min_value=5,
        max_value=100,
        initial=65.0,
        label="Kelembapan Relatif (%)",
        widget=forms.NumberInput(attrs={"class": "form-control", "step": "0.1", "min": "5", "max": "100"}),
    )
    ph = forms.FloatField(
        min_value=3.0,
        max_value=10.0,
        initial=6.5,
        label="pH Tanah",
        widget=forms.NumberInput(attrs={"class": "form-control", "step": "0.1", "min": "3.0", "max": "10.0"}),
    )
    curah_hujan = forms.FloatField(
        min_value=0,
        max_value=500,
        initial=140.0,
        label="Curah Hujan (mm)",
        widget=forms.NumberInput(attrs={"class": "form-control", "step": "0.1", "min": "0", "max": "500"}),
    )
