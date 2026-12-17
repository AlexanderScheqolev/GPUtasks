// редукция в два прохода.
// проход 1: каждая группа суммирует свою часть массива (цикл с шагом
// get_global_size) и сворачивает 256 частичных сумм деревом в локальной
// памяти; сумма группы уходит в b[номер группы].
// проход 2: то же ядро запускается одной группой на массиве b,
// и итоговая сумма записывается прямо в result[0].
kernel void reduce(global const float* a,
                   global float* b,
                   global float* result,
                   const int n,
                   local float* sdata) {
    const int lid = get_local_id(0);
    const int lsize = get_local_size(0);
    // каждый поток суммирует элементы с шагом в размер всего запуска
    float sum = 0;
    for (int i = get_global_id(0); i < n; i += get_global_size(0)) {
        sum += a[i];
    }
    sdata[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    // дерево редукции: шаг за шагом половина потоков складывает пары
    for (int s = lsize/2; s > 0; s >>= 1) {
        if (lid < s) { sdata[lid] += sdata[lid + s]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        if (get_num_groups(0) == 1) { result[0] = sdata[0]; }
        else { b[get_group_id(0)] = sdata[0]; }
    }
}

// включительное сканирование одного блока из 256 элементов
// (алгоритм Хиллиса-Стила в локальной памяти).
// сумма всего блока записывается в block_sums[номер группы].
kernel void scan_blocks(global const float* a,
                        global float* result,
                        global float* block_sums,
                        const int n,
                        local float* tmp) {
    const int lid = get_local_id(0);
    const int lsize = get_local_size(0);
    const int i = get_group_id(0)*lsize + lid;
    tmp[lid] = (i < n) ? a[i] : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    // на шаге offset каждый поток прибавляет элемент в offset позициях левее
    for (int offset = 1; offset < lsize; offset <<= 1) {
        const float y = (lid >= offset) ? tmp[lid - offset] : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        tmp[lid] += y;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (i < n) { result[i] = tmp[lid]; }
    if (lid == lsize-1) { block_sums[get_group_id(0)] = tmp[lid]; }
}

// сканирование маленького массива (сумм блоков) одной группой.
// каждый поток последовательно сканирует свой кусок, потом суммы кусков
// сканируются деревом Хиллиса-Стила, и к каждому куску прибавляется
// сумма всех предыдущих кусков.
kernel void scan_small(global const float* a,
                       global float* result,
                       const int n,
                       local float* tmp) {
    const int lid = get_local_id(0);
    const int lsize = get_local_size(0);
    const int chunk = (n + lsize - 1)/lsize;
    const int begin = lid*chunk;
    const int end = min(begin + chunk, n);
    // обычный последовательный скан своего куска
    float sum = 0;
    for (int i = begin; i < end; ++i) {
        sum += a[i];
        result[i] = sum;
    }
    tmp[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    // сканируем суммы кусков
    for (int offset = 1; offset < lsize; offset <<= 1) {
        const float y = (lid >= offset) ? tmp[lid - offset] : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        tmp[lid] += y;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    // прибавляем исключительный префикс (сумму предыдущих кусков)
    const float off = (lid > 0) ? tmp[lid - 1] : 0.0f;
    for (int i = begin; i < end; ++i) { result[i] += off; }
}

// прибавляем к элементам каждого блока сумму всех предыдущих блоков
// (это исключительный префикс отсканированных сумм блоков)
kernel void scan_add_offsets(global float* result,
                             global const float* scanned_sums,
                             const int n) {
    const int i = get_global_id(0);
    if (i >= n) { return; }
    const int block = get_group_id(0);
    if (block > 0) { result[i] += scanned_sums[block - 1]; }
}
