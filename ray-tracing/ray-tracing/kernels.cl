typedef struct { float t; float3 point; float3 normal; } Hit;

// свой генератор случайных чисел на видеокарте: хеш от номера пикселя
// и номера кадра, у каждого пикселя получается своя последовательность
uint wang_hash(uint seed) {
    seed = (seed ^ 61u) ^ (seed >> 16);
    seed *= 9u;
    seed = seed ^ (seed >> 4);
    seed *= 0x27d4eb2du;
    seed = seed ^ (seed >> 15);
    return seed;
}

// случайное число в [0, 1)
float rand01(uint* state) {
    *state = wang_hash(*state);
    return (float)(*state >> 8) * (1.0f/16777216.0f);
}

// случайная точка внутри единичного шара (нужна для рассеяния луча).
// тот же метод через кватернионы, что и в random.hh на процессоре
float3 random_in_unit_sphere(uint* state) {
    float4 x;
    float sq;
    int tries = 0;
    do {
        x.x = 2.f*rand01(state) - 1.f;
        x.y = 2.f*rand01(state) - 1.f;
        x.z = 2.f*rand01(state) - 1.f;
        x.w = 2.f*rand01(state) - 1.f;
        sq = dot(x, x);
        if (++tries > 1000) { return (float3)(0.f, 0.f, 1.f); }
    } while (sq >= 1.f);
    return (float3)(2*(x.y*x.w + x.x*x.z),
                    2*(x.z*x.w - x.x*x.y),
                    x.x*x.x + x.w*x.w - x.y*x.y - x.z*x.z) / sq;
}

// пересечение луча со сферой: решаем квадратное уравнение,
// формулы один в один как в Sphere::hit из scene.hh
Hit sphere_hit(float4 sph, float3 ro, float3 rd, float t_min, float t_max) {
    Hit h;
    h.t = 0.f;
    const float3 oc = ro - sph.xyz;
    const float a = dot(rd, rd);
    const float b = dot(oc, rd);
    const float c = dot(oc, oc) - sph.w*sph.w;
    const float discriminant = b*b - a*c;
    if (discriminant > 0.f) {
        const float d = sqrt(discriminant);
        // сначала ближний корень, если не подходит — дальний
        float t = (-b - d)/a;
        bool success = (t_min < t && t < t_max);
        if (!success) {
            t = (-b + d)/a;
            success = (t_min < t && t < t_max);
        }
        if (success) {
            h.t = t;
            h.point = ro + t*rd;
            h.normal = (h.point - sph.xyz)/sph.w;
        }
    }
    return h;
}

// трассировка луча: до 50 отскоков, при каждом попадании луч
// рассеивается в случайную сторону и теряет половину света
float3 trace(float3 ro, float3 rd, global const float4* spheres, uint* state) {
    float factor = 1.f;
    const int max_depth = 50;
    for (int depth = 0; depth < max_depth; ++depth) {
        // ищем ближайшее пересечение среди двух сфер сцены
        Hit hit;
        hit.t = 0.f;
        float t_max = FLT_MAX;
        for (int s = 0; s < 2; ++s) {
            const Hit h = sphere_hit(spheres[s], ro, rd, 1e-3f, t_max);
            if (h.t > 0.f) { hit = h; t_max = h.t; }
        }
        if (hit.t > 0.f) {
            ro = hit.point;
            rd = hit.normal + random_in_unit_sphere(state);
            factor *= 0.5f;
        } else {
            break;
        }
    }
    // цвет неба — градиент по вертикали; unit() страхует от нулевого
    // направления, как в vector.hh
    const float len = length(rd);
    const float3 u = (len == 0.f) ? rd : rd/len;
    const float t = 0.5f*(u.y + 1.0f);
    return factor*((1.f-t)*(float3)(1.f, 1.f, 1.f) + t*(float3)(0.5f, 0.7f, 1.f));
}

// один поток = один пиксель
kernel void ray_tracing_kernel(global float* pixels,
                               const int nx, const int ny, const int nrays,
                               const float4 llc, const float4 horizontal,
                               const float4 vertical, const float4 origin,
                               global const float4* spheres,
                               const uint frame) {
    const int i = get_global_id(0);
    const int j = get_global_id(1);
    if (i >= nx || j >= ny) { return; }
    // зерно ГПСЧ зависит от пикселя и кадра, чтобы кадры не были одинаковыми
    uint state = wang_hash((uint)(j*nx + i) ^ (frame*2654435761u));
    float3 sum = (float3)(0.f, 0.f, 0.f);
    for (int k = 0; k < nrays; ++k) {
        // случайное смещение внутри пикселя — сглаживание
        const float u = ((float)i + rand01(&state)) / (float)nx;
        const float v = ((float)j + rand01(&state)) / (float)ny;
        const float3 dir = llc.xyz + u*horizontal.xyz + v*vertical.xyz - origin.xyz;
        sum += trace(origin.xyz, dir, spheres, &state);
    }
    sum /= (float)nrays;
    sum = sqrt(sum); // гамма-коррекция, gamma = 2
    const int idx = j*nx + i;
    pixels[3*idx + 0] = sum.x;
    pixels[3*idx + 1] = sum.y;
    pixels[3*idx + 2] = sum.z;
}
