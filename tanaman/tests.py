from django.test import Client, TestCase
from django.urls import reverse


class AgroRekomendasiMinimalTest(TestCase):
    def setUp(self):
        self.client = Client()

    def test_rekomendasi_root_get_and_post(self):
        root_url = reverse("tanaman:rekomendasi")
        self.assertEqual(root_url, "/")

        get_resp = self.client.get(root_url)
        self.assertEqual(get_resp.status_code, 200)
        self.assertContains(get_resp, "Rekomendasi Tanaman Pertanian")
        self.assertContains(get_resp, "preset-btn")
        self.assertContains(get_resp, "advancedNumericAccordion")
        self.assertNotContains(get_resp, "id_wilayah")
        self.assertNotContains(get_resp, "Dashboard")
        self.assertNotContains(get_resp, "Riwayat Analisis")
        self.assertNotContains(get_resp, "Informasi")

        post_resp = self.client.post(
            root_url,
            data={
                "nama_lahan": "Lahan Uji Sawah",
                "nitrogen": 90,
                "fosfor": 42,
                "kalium": 43,
                "suhu": 21.0,
                "kelembapan": 82.0,
                "ph": 6.5,
                "curah_hujan": 220.0,
            },
        )
        self.assertEqual(post_resp.status_code, 200)
        self.assertContains(post_resp, "top3ProbChart")
        self.assertContains(post_resp, "Kategori Curah Hujan")
        self.assertContains(post_resp, "Cetak Hasil")
        self.assertNotContains(post_resp, "Validasi Konteks Wilayah")

    def test_evaluasi_tabs(self):
        eval_url = reverse("tanaman:evaluasi")
        self.assertEqual(eval_url, "/evaluasi/")

        for tab in ("metrik", "confusion", "dataset"):
            resp = self.client.get(eval_url, {"tab": tab})
            self.assertEqual(resp.status_code, 200)
            self.assertNotContains(resp, "Jawa Timur")

    def test_removed_routes_return_404(self):
        for path in ("/riwayat/", "/informasi/", "/rekomendasi/"):
            resp = self.client.get(path)
            self.assertEqual(resp.status_code, 404)
