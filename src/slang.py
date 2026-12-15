"""Informal Indonesian -> standard form. Built from the most frequent
non-standard tokens in the LMS review dataset. Extend as you find more."""

SLANG_DICT = {
    # negation
    "ga": "tidak", "gak": "tidak", "gk": "tidak", "g": "tidak", "nggak": "tidak",
    "ngga": "tidak", "ngak": "tidak", "enggak": "tidak", "engga": "tidak", "tdk": "tidak",
    "tak": "tidak", "kagak": "tidak", "gaada": "tidak ada", "gada": "tidak ada",
    "gabisa": "tidak bisa", "gbisa": "tidak bisa", "gajelas": "tidak jelas",
    "gausah": "tidak usah", "blm": "belum", "jgn": "jangan",
    # common abbreviations
    "yg": "yang", "dgn": "dengan", "dg": "dengan", "utk": "untuk", "tp": "tapi",
    "tpi": "tapi", "krn": "karena", "karna": "karena", "soalnya": "karena",
    "sdh": "sudah", "udh": "sudah", "udah": "sudah", "dah": "sudah", "jd": "jadi",
    "jg": "juga", "aja": "saja", "aj": "saja", "cuman": "cuma", "doang": "saja",
    "klo": "kalau", "kalo": "kalau", "kl": "kalau", "bs": "bisa", "bgt": "banget",
    "bngt": "banget", "sm": "sama", "trs": "terus", "trus": "terus", "tetep": "tetap",
    "pdhl": "padahal", "sampe": "sampai", "abis": "habis", "liat": "lihat",
    "pake": "pakai", "dipake": "dipakai", "bikin": "buat",
    "dapet": "dapat", "dikasih": "diberi", "gimana": "bagaimana",
    "gini": "begini", "gitu": "begitu", "kaya": "seperti", "kayak": "seperti",
    "kek": "seperti", "kyk": "seperti", "mulu": "terus", "bener": "benar",
    "benerin": "perbaiki", "tambahin": "tambahkan", "masukin": "masukkan",
    "makasih": "terima kasih", "terimakasih": "terima kasih", "trims": "terima kasih",
    "thx": "terima kasih", "tq": "terima kasih", "skrg": "sekarang", "dr": "dari",
    "krna": "karena", "msh": "masih", "lg": "lagi", "lgi": "lagi", "sy": "saya",
    "aku": "saya", "gw": "saya", "gue": "saya", "ak": "saya", "km": "kamu",
    "tau": "tahu", "ngerti": "mengerti", "nunggu": "tunggu", "nyoba": "coba",
    "ngebug": "bug", "ngelag": "lag", "lemot": "lambat", "lelet": "lambat",
    "eror": "error", "erorr": "error", "eror2": "error", "apk": "aplikasi",
    "app": "aplikasi", "apps": "aplikasi", "aplikasinya": "aplikasi",
    "appnya": "aplikasi", "apknya": "aplikasi", "hp": "handphone", "notif": "notifikasi",
    "mantab": "mantap", "mantul": "mantap", "mantep": "mantap", "josss": "mantap",
    "oke": "ok", "okee": "ok", "okay": "ok", "sip": "ok", "yaa": "ya", "ni": "ini",
    "tuh": "itu", "ko": "kok", "ky": "seperti", "dl": "dulu", "dlu": "dulu",
    "jdi": "jadi", "kmrn": "kemarin", "smpe": "sampai",
    "matkul": "mata kuliah", "mhs": "mahasiswa", "absen": "presensi",
    "absensi": "presensi",
    # common English in Indonesian reviews (map to Indonesian so features merge)
    "good": "bagus", "nice": "bagus", "great": "bagus", "best": "terbaik",
    "bad": "buruk", "useless": "tidak berguna", "helpful": "membantu",
    "easy": "mudah", "love": "suka", "slow": "lambat", "please": "tolong", "pls": "tolong",
}
