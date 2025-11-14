import numpy as np

# ---------------------------
# 1) 0 ile 9 arasındaki tek boyutlu dizi
rec_num1 = np.arange(10)
print("1) Tek boyutlu dizi:", rec_num1)

# 2) 3x4 sıfır matrisi
rec_mat_zeros = np.zeros((3, 4))
print("\n2) 3x4 sıfır matrisi:\n", rec_mat_zeros)

# 3) 2x3 birler matrisi
rec_mat_ones = np.ones((2, 3))
print("\n3) 2x3 birler matrisi:\n", rec_mat_ones)

# 4) np.arange(12).reshape(3,4) dizisinin özellikleri
rec_arr = np.arange(12).reshape(3, 4)
print("\n4) Shape:", rec_arr.shape, "Size:", rec_arr.size, "Ndim:", rec_arr.ndim)

# 5) Listeyi int64 dizisine dönüştür
rec_list = [10, 20, 30, 40]
rec_int64 = np.array(rec_list, dtype=np.int64)
print("\n5) int64 dizisi:", rec_int64)

# 6) 5 < eleman < 15
rec_arr2 = np.arange(20)
rec_filtered = rec_arr2[(rec_arr2 > 5) & (rec_arr2 < 15)]
print("\n6) 5 < eleman < 15:", rec_filtered)

# 7-8) Dizilerin toplamı ve çarpımı
rec_a = np.array([1, 2, 3])
rec_b = np.array([4, 5, 6])
rec_sum = rec_a + rec_b
rec_mul = rec_a * rec_b
print("\n7-8) Toplam:", rec_sum, "Çarpım:", rec_mul)

# 9) M matrisini oluştur
rec_M = np.arange(1, 26).reshape(5, 5)
print("\n9) 5x5 Matris M:\n", rec_M)

# 10) İkinci satır ve üçüncü sütun
rec_second_row = rec_M[1, :]
rec_third_col = rec_M[:, 2]
print("\n10) İkinci satır:", rec_second_row)
print("    Üçüncü sütun:", rec_third_col)

# 11-12) Matris transpoz
rec_rand_mat = np.random.randint(0, 10, (3, 2))
rec_transpose = rec_rand_mat.T
print("\n11-12) Orijinal 3x2 matris:\n", rec_rand_mat)
print("       Transpozu 2x3:\n", rec_transpose)

# 13-14) NaN sayısı
rec_nan_arr = np.array([1, 2, np.nan, 4, 5, np.nan, 7])
rec_nan_count = np.isnan(rec_nan_arr).sum()
print("\n13-14) NaN sayısı:", rec_nan_count)

# 15-16) 5x5 rastgele matrisin istatistikleri
rec_rand5 = np.random.randint(0, 10, (5, 5))
rec_mean = rec_rand5.mean()
rec_max = rec_rand5.max()
rec_std_col = rec_rand5.std(axis=0)
print("\n15-16) 5x5 matris:\n", rec_rand5)
print("Ortalama:", rec_mean, "Maksimum:", rec_max)
print("Sütun bazında standart sapma:", rec_std_col)

# 17) Hstack ve Vstack
rec_a2 = np.array([1, 2])
rec_b2 = np.array([3, 4])
rec_hstack = np.hstack((rec_a2, rec_b2))
rec_vstack = np.vstack((rec_a2, rec_b2))
print("\n17) HStack:", rec_hstack)
print("     VStack:\n", rec_vstack)

# 18-19) Matris çarpımı
rec_A = np.array([[1, 2], [3, 4]])
rec_B = np.array([[5, 6], [7, 8]])
rec_dot = np.dot(rec_A, rec_B)
print("\n18-19) Matris çarpımı:\n", rec_dot)

# 20-21) Matris merkezleme
rec_rand5_2 = np.random.rand(5, 5)
rec_centered = rec_rand5_2 - rec_rand5_2.mean(axis=0)
print("\n20-21) Merkezlenmiş matris:\n", rec_centered)

# 22-24) Determinant ve inverse
rec_C = np.array([[4, 7], [2, 6]])
rec_det = np.linalg.det(rec_C)
rec_inv = np.linalg.inv(rec_C)
rec_identity_check = np.allclose(np.dot(rec_C, rec_inv), np.eye(2))
print("\n22-24) Determinant:", rec_det)
print("Inverse:\n", rec_inv)
print("Birim matris kontrolü:", rec_identity_check)

# 25) Benzersiz eleman ve tekrar sayısı
rec_data = np.array([1, 2, 1, 4, 5, 2, 7, 1])
rec_unique, rec_counts = np.unique(rec_data, return_counts=True)
print("\n25) Benzersiz elemanlar:", rec_unique)
print("    Tekrar sayıları:", rec_counts)

# 26-27) Normal dağılımdan sayı ve clip
rec_rand_norm = np.random.randn(100)
rec_clipped = np.clip(rec_rand_norm, -2, 2)
print("\n26-27) Clip sonrası değerler:\n", rec_clipped)

# 28-29) Inner ve outer product
rec_v1 = np.array([1, 2, 3])
rec_v2 = np.array([4, 5, 6])
rec_inner = np.inner(rec_v1, rec_v2)
rec_outer = np.outer(rec_v1, rec_v2)
print("\n28-29) Inner product:", rec_inner)
print("          Outer product:\n", rec_outer)

# 30) Büyük liste ve NumPy dizisi
py_list = list(range(1_000_000))
np_array = np.array(py_list)
print("\n30) Büyük NumPy dizisi boyutu:", np_array.shape)

# Karar Tensöründe Eksen Tabanlı Filtreleme
rec_tensor = np.random.rand(5, 20, 8)
rec_time_mean = rec_tensor.mean(axis=(0, 2))
rec_global_mean = rec_tensor.mean()
rec_tensor_centered = rec_tensor - rec_global_mean
print("\nKarar Tensörü zaman adımı ortalaması (20 eleman):\n", rec_time_mean)
print("Tensör global ortalama ile merkezlenmiş, örnek 0. deneme:\n", rec_tensor_centered[0])

# Öklid Uzaklığı
rec_A_pts = np.random.rand(50, 4)
rec_B_ref = np.random.rand(1, 4)
rec_dist = np.linalg.norm(rec_A_pts - rec_B_ref, axis=1)
rec_min_idx = np.argmin(rec_dist)
print("\nÖklid uzaklığı minimum indeks:", rec_min_idx)

# Finansal Volatilite Matrisi
rec_prices = np.random.rand(120, 6)*100
rec_returns = np.diff(rec_prices, axis=0) / rec_prices[:-1]
rec_cov = np.cov(rec_returns, rowvar=False)
rec_eigvals, rec_eigvecs = np.linalg.eig(rec_cov)
rec_min_eigvec = rec_eigvecs[:, np.argmin(rec_eigvals)]
print("\nFinansal en düşük riskli özvektör:\n", rec_min_eigvec)

# 2D Evrişim Çekirdeği
rec_img = np.random.rand(20, 20)
rec_kernel = np.ones((3, 3))/9
rec_conv = np.array([[np.sum(rec_img[i:i+3, j:j+3]*rec_kernel) for j in range(18)] for i in range(18)])
print("\n2D Convolution örnek sonucu (18x18):\n", rec_conv)

# İklim Anomali Tespiti
rec_climate = np.random.rand(10, 30, 2)
rec_climate_mean = rec_climate.mean(axis=(0, 1))
rec_anomaly = rec_climate - rec_climate_mean.reshape(1, 1, 2)
print("\nİklim anomali tensörü örnek:\n", rec_anomaly[0,0])

# Çoklu Eksen Sıralaması
rec_scores = np.random.randint(0, 100, (100, 3))
rec_order = np.lexsort((rec_scores[:,0], -rec_scores[:,2]))
rec_top10 = rec_scores[rec_order][:10]
print("\nEn iyi 10 öğrencinin puanları:\n", rec_top10)

# Eşitsiz Gruplama
rec_series = np.random.rand(1000)
rec_splits = np.array_split(rec_series, [50, 200, 500])
rec_percentiles = [np.percentile(g, 90) for g in rec_splits]
print("\nGrupların %90 persentilleri:", rec_percentiles)

# Matris Birleştirme ve C ile çarpım (düzeltilmiş)
rec_A_stack = np.random.rand(5, 10)
rec_B_stack = np.random.rand(5, 10)
rec_C_stack = np.random.rand(10, 10)
rec_tensor_stack = np.stack((rec_A_stack, rec_B_stack), axis=0)  # (2,5,10)
# Her matris için C ile çarp
rec_tensor_reshaped = np.array([mat @ rec_C_stack for mat in rec_tensor_stack])
print("\nStack ve C ile çarpılmış matris boyutu:", rec_tensor_reshaped.shape)

# NaN Doldurma
rec_nan_mat = np.random.rand(20,5)
nan_indices = np.random.choice(20*5, 10, replace=False)
rec_nan_mat.ravel()[nan_indices] = np.nan
rec_col_median = np.nanmedian(rec_nan_mat, axis=0)
rec_nan_filled = np.where(np.isnan(rec_nan_mat), rec_col_median, rec_nan_mat)
print("\nNaN doldurulmuş matris örnek:\n", rec_nan_filled[0])

# Özel Birleştirme ve İndeksleme
rec_A_spec = np.random.rand(10,3)
rec_B_spec = np.random.rand(10,3)
rec_new_mat = np.c_[rec_A_spec[:,0], rec_B_spec[:,1], rec_A_spec[:,2]]
rec_stat_vec = np.array([
    np.median(rec_new_mat[:,0]),
    np.std(rec_new_mat[:,1]),
    np.sum(rec_new_mat[:,2])
])
print("\nÖzel birleşim istatistik vektörü (ort, std, toplam):", rec_stat_vec)
