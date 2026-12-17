// поэлементное умножение векторов: каждый поток считает один элемент
kernel void vector_times_vector(global float* a,
                                global float* b,
                                global float* result) {
    const int i = get_global_id(0);
    result[i] = a[i] * b[i];
}

// умножение матрицы на вектор.
// одна группа из 256 потоков считает сразу 4 строки результата.
// вектор b порциями кладём в локальную память: он нужен всем 4 строкам,
// и читать его из глобальной памяти по 4 раза было бы расточительно.
// частичные суммы каждой строки складываем деревом в локальной памяти.
kernel void matrix_times_vector(global const float* a,
                                global const float* b,
                                global float* result,
                                const int n,
                                local float* sdata) {
    const int lid = get_local_id(0);
    const int lsize = get_local_size(0);
    const int row0 = get_group_id(0)*4;
    // у каждого потока свои 4 накопителя — по одному на строку
    float sum0 = 0, sum1 = 0, sum2 = 0, sum3 = 0;
    for (int base = 0; base < n; base += lsize) {
        const int j = base + lid;
        // каждый поток грузит один элемент вектора b в локальную память
        sdata[lid] = (j < n) ? b[j] : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (j < n) {
            const float bj = sdata[lid];
            // доступ к матрице coalesced: соседние потоки читают соседние элементы
            if (row0+0 < n) { sum0 += a[(row0+0)*n + j]*bj; }
            if (row0+1 < n) { sum1 += a[(row0+1)*n + j]*bj; }
            if (row0+2 < n) { sum2 += a[(row0+2)*n + j]*bj; }
            if (row0+3 < n) { sum3 += a[(row0+3)*n + j]*bj; }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    // выкладываем частичные суммы в локальную память (4 блока по 256)
    sdata[0*lsize + lid] = sum0;
    sdata[1*lsize + lid] = sum1;
    sdata[2*lsize + lid] = sum2;
    sdata[3*lsize + lid] = sum3;
    barrier(CLK_LOCAL_MEM_FENCE);
    // дерево редукции: на каждом шаге половина потоков прибавляет сумму соседа
    for (int s = lsize/2; s > 0; s >>= 1) {
        if (lid < s) {
            sdata[0*lsize + lid] += sdata[0*lsize + lid + s];
            sdata[1*lsize + lid] += sdata[1*lsize + lid + s];
            sdata[2*lsize + lid] += sdata[2*lsize + lid + s];
            sdata[3*lsize + lid] += sdata[3*lsize + lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    // нулевой поток записывает готовые 4 элемента результата
    if (lid == 0) {
        if (row0+0 < n) { result[row0+0] = sdata[0*lsize]; }
        if (row0+1 < n) { result[row0+1] = sdata[1*lsize]; }
        if (row0+2 < n) { result[row0+2] = sdata[2*lsize]; }
        if (row0+3 < n) { result[row0+3] = sdata[3*lsize]; }
    }
}

// умножение матриц тайлами 16x16.
// группа 16x16 потоков считает квадрат 16x16 элементов результата.
// тайлы a и b грузятся в локальную память и переиспользуются 16 раз,
// поэтому из глобальной памяти каждый элемент читается только один раз.
kernel void matrix_times_matrix(global const float* a,
                                global const float* b,
                                global float* result,
                                const int n,
                                local float* sa,
                                local float* sb) {
    const int j = get_global_id(0);
    const int i = get_global_id(1);
    const int lj = get_local_id(0);
    const int li = get_local_id(1);
    const int ts = get_local_size(0);
    float sum = 0;
    for (int t = 0; t < n; t += ts) {
        // каждый поток грузит по одному элементу из a и из b
        sa[li*ts + lj] = a[i*n + t + lj];
        sb[li*ts + lj] = b[(t + li)*n + j];
        barrier(CLK_LOCAL_MEM_FENCE);
        // считаем скалярное произведение куска строки на кусок столбца
        for (int k = 0; k < ts; ++k) {
            sum += sa[li*ts + k]*sb[k*ts + lj];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    result[i*n + j] = sum;
}
