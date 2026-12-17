// шаг 1: плотность и давление. один поток = одна частица.
// частицы-соседи грузятся тайлами в локальную память и переиспользуются
// всей группой (стиль n-body), чтобы не читать глобальную память по кругу
kernel void density_pressure(global const float2* pos,
                             global float* density,
                             global float* pressure,
                             const int n,
                             const float h2,
                             const float mass_poly6,
                             const float gas_const,
                             const float rest_density,
                             local float2* lpos) {
    const int i = get_global_id(0);
    const int lid = get_local_id(0);
    const int lsize = get_local_size(0);
    const float2 pi = (i < n) ? pos[i] : (float2)(0.f, 0.f);
    float sum = 0.f;
    for (int base = 0; base < n; base += lsize) {
        const int j = base + lid;
        // каждый поток грузит одну частицу-соседа в локальную память
        lpos[lid] = (j < n) ? pos[j] : (float2)(0.f, 0.f);
        barrier(CLK_LOCAL_MEM_FENCE);
        const int lim = min(lsize, n - base);
        for (int k = 0; k < lim; ++k) {
            const float2 d = lpos[k] - pi;
            const float sd = dot(d, d);
            if (sd < h2) {
                // ядро poly6, self-вклад тоже учитывается (как на CPU)
                const float t = h2 - sd;
                sum += mass_poly6*t*t*t;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (i < n) {
        density[i] = sum;
        pressure[i] = gas_const*(sum - rest_density);
    }
}

// шаг 2: силы давления и вязкости + гравитация.
// формулы и знаки констант один в один как в процессорной версии
kernel void forces(global const float2* pos,
                   global const float2* vel,
                   global const float* density,
                   global const float* pressure,
                   global float2* force,
                   const int n,
                   const float h,
                   const float mass,
                   const float spiky_grad,
                   const float visc_const,
                   const float visc_laplacian,
                   const float2 gravity,
                   local float2* lpos,
                   local float2* lvel,
                   local float* lden,
                   local float* lpre) {
    const int i = get_global_id(0);
    const int lid = get_local_id(0);
    const int lsize = get_local_size(0);
    const float2 pi = (i < n) ? pos[i] : (float2)(0.f, 0.f);
    const float2 vi = (i < n) ? vel[i] : (float2)(0.f, 0.f);
    const float pi_pre = (i < n) ? pressure[i] : 0.f;
    const float pi_den = (i < n) ? density[i] : 0.f;
    float2 fp = (float2)(0.f, 0.f);
    float2 fv = (float2)(0.f, 0.f);
    for (int base = 0; base < n; base += lsize) {
        const int j = base + lid;
        // грузим тайл соседей: позиции, скорости, плотности, давления
        lpos[lid] = (j < n) ? pos[j] : (float2)(0.f, 0.f);
        lvel[lid] = (j < n) ? vel[j] : (float2)(0.f, 0.f);
        lden[lid] = (j < n) ? density[j] : 0.f;
        lpre[lid] = (j < n) ? pressure[j] : 0.f;
        barrier(CLK_LOCAL_MEM_FENCE);
        const int lim = min(lsize, n - base);
        for (int k = 0; k < lim; ++k) {
            const int jj = base + k;
            if (jj == i) { continue; } // сама на себя не давим
            const float2 delta = lpos[k] - pi;
            const float r = length(delta);
            if (r < h) {
                const float2 u = (r > 0.f) ? delta/r : (float2)(0.f, 0.f);
                const float hr = h - r;
                fp += -u*mass*(pi_pre + lpre[k])/(2.f*lden[k])*spiky_grad*hr*hr;
                fv += visc_const*mass*(lvel[k] - vi)/lden[k]*visc_laplacian*hr;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (i < n) { force[i] = fp + fv + gravity*pi_den; }
}

// шаг 3: явный Эйлер и отражение от границ окна
kernel void positions(global float2* pos,
                      global float2* vel,
                      global const float2* force,
                      global const float* density,
                      const int n,
                      const float dt,
                      const float eps,
                      const float damping,
                      const float width,
                      const float height) {
    const int i = get_global_id(0);
    if (i >= n) { return; }
    float2 v = vel[i] + dt*force[i]/density[i];
    float2 p = pos[i] + dt*v;
    if (p.x - eps < 0.f) { v.x *= damping; p.x = eps; }
    if (p.x + eps > width) { v.x *= damping; p.x = width - eps; }
    if (p.y - eps < 0.f) { v.y *= damping; p.y = eps; }
    if (p.y + eps > height) { v.y *= damping; p.y = height - eps; }
    vel[i] = v;
    pos[i] = p;
}
