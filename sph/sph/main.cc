// Задача 5. Гидродинамика сглаженных частиц (SPH).
// Процессорная версия — из шаблона курса, на OpenCL
// переписаны три шага симуляции: плотность/давление, силы, новые позиции.
// Один поток видеокарты считает одну частицу, соседи грузятся тайлами
// в локальную память (стиль n-body из презентации gpc-06).
// Режимы запуска: без аргументов — CPU в окне, "gpu" — GPU в окне,
// "bench" — замеры без окна, "verify" — численная сверка CPU и GPU.

#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#define CL_HPP_ENABLE_EXCEPTIONS
#define CL_HPP_TARGET_OPENCL_VERSION 120
#define CL_HPP_MINIMUM_OPENCL_VERSION 120

#if defined(__APPLE__) || defined(__MACOSX)
#include <OpenCL/cl.hpp>
#else
#include <CL/cl2.hpp>
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

#include <cctype>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <GL/glew.h>
#include <GL/glut.h>

#include "opengl.hh"
#include "vector.hh"

using clock_type = std::chrono::high_resolution_clock;
using float_duration = std::chrono::duration<float>;
using vec2 = Vector<float,2>;

// константы симуляции
constexpr const float kernel_radius = 16;      // радиус сглаживания h
constexpr const float particle_mass = 65;      // масса частицы
constexpr const float poly6 = 315.f/(65.f*float(M_PI)*std::pow(kernel_radius,9));
constexpr const float spiky_grad = -45.f/(float(M_PI)*std::pow(kernel_radius,6));
constexpr const float visc_laplacian = 45.f/(float(M_PI)*std::pow(kernel_radius,6));
constexpr const float gas_const = 2000.f;      // жёсткость "газа"
constexpr const float rest_density = 1000.f;   // плотность покоя
constexpr const float visc_const = 250.f;      // вязкость
constexpr const vec2 G(0.f, 12000*-9.8f);      // гравитация

// частица: позиция, скорость, сила, плотность и давление
struct Particle {

    vec2 position;
    vec2 velocity;
    vec2 force;
    float density;
    float pressure;

    Particle() = default;
    inline explicit Particle(vec2 x): position(x) {}

};

std::vector<Particle> particles;
bool particles_dirty = true;

// начальная расстановка: сетка частиц с случайным дрожанием,
// чтобы симметрия не сохранялась слишком долго
void generate_particles(float step = 1.5f*kernel_radius) {
    std::random_device dev;
    std::default_random_engine prng(dev());
    float jitter = 1;
    std::uniform_real_distribution<float> dist_x(-jitter,jitter);
    std::uniform_real_distribution<float> dist_y(-jitter,jitter);
    float x0 = window_width*0.25f;
    float x1 = window_width*0.75f;
    float y0 = window_height*0.20f;
    float y1 = window_height*1.00f;
    for (float x=x0; x<x1; x+=step) {
        for (float y=y0; y<y1; y+=step) {
            particles.emplace_back(vec2{x+dist_x(prng),y+dist_y(prng)});
        }
    }
    particles_dirty = true;
    std::clog << "No. of particles: " << particles.size() << std::endl;
}

// шаг 1 на процессоре: плотность и давление каждой частицы
void compute_density_and_pressure() {
    const auto kernel_radius_squared = kernel_radius*kernel_radius;
    #pragma omp parallel for schedule(dynamic)
    for (auto& a : particles) {
        float sum = 0;
        for (auto& b : particles) {
            auto sd = square(b.position-a.position);
            if (sd < kernel_radius_squared) {
                // ядро poly6: вклад соседа убывает с расстоянием
                sum += particle_mass*poly6*std::pow(kernel_radius_squared-sd, 3);
            }
        }
        a.density = sum;
        a.pressure = gas_const*(a.density - rest_density);
    }
}

// шаг 2 на процессоре: силы давления, вязкости и гравитации
void compute_forces() {
    #pragma omp parallel for schedule(dynamic)
    for (auto& a : particles) {
        vec2 pressure_force(0.f, 0.f);
        vec2 viscosity_force(0.f, 0.f);
        for (auto& b : particles) {
            if (&a == &b) { continue; } // сама на себя не давим
            auto delta = b.position - a.position;
            auto r = length(delta);
            if (r < kernel_radius) {
                // сила давления: градиент ядра spiky
                pressure_force += -unit(delta)*particle_mass*(a.pressure + b.pressure)
                    / (2.f * b.density)
                    * spiky_grad*std::pow(kernel_radius-r,2.f);
                // сила вязкости: лапласиан ядра viscosity
                viscosity_force += visc_const*particle_mass*(b.velocity - a.velocity)
                    / b.density * visc_laplacian*(kernel_radius-r);
            }
        }
        vec2 gravity_force = G * a.density;
        a.force = pressure_force + viscosity_force + gravity_force;
    }
}

// шаг 3 на процессоре: интегрирование по Эйлеру и границы окна
void compute_positions() {
    const float time_step = 0.0008f;
    const float eps = kernel_radius;
    const float damping = -0.5f;
    #pragma omp parallel for
    for (auto& p : particles) {
        // явный Эйлер
        p.velocity += time_step*p.force/p.density;
        p.position += time_step*p.velocity;
        // отражение от стенок с потерей скорости
        if (p.position(0)-eps < 0.0f) {
            p.velocity(0) *= damping;
            p.position(0) = eps;
        }
        if (p.position(0)+eps > window_width) {
            p.velocity(0) *= damping;
            p.position(0) = window_width-eps;
        }
        if (p.position(1)-eps < 0.0f) {
            p.velocity(1) *= damping;
            p.position(1) = eps;
        }
        if (p.position(1)+eps > window_height) {
            p.velocity(1) *= damping;
            p.position(1) = window_height-eps;
        }
    }
}

// исходник ядер для видеокарты
// kernels.cl ищем в рабочем каталоге и рядом с исполняемым файлом,
// чтобы запуск работал из любого каталога (в том числе двойным кликом)
std::string read_kernels() {
    std::string dirs[4] = {".", ".."};
#ifdef _WIN32
    char exe[MAX_PATH];
    const DWORD n = GetModuleFileNameA(nullptr, exe, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        const std::string p(exe, n);
        const std::size_t slash = p.find_last_of("\\/");
        dirs[2] = p.substr(0, slash);
        dirs[3] = p.substr(0, slash) + "/..";
    }
#else
    char exe[4096];
    const ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe)-1);
    if (n > 0) {
        exe[n] = '\0';
        const std::string p(exe);
        const std::size_t slash = p.find_last_of('/');
        dirs[2] = p.substr(0, slash);
        dirs[3] = p.substr(0, slash) + "/..";
    }
#endif
    for (int i = 0; i < 4; ++i) {
        if (dirs[i].empty()) { continue; }
        std::ifstream f(dirs[i] + "/kernels.cl");
        if (f) {
            return std::string((std::istreambuf_iterator<char>(f)),
                               std::istreambuf_iterator<char>());
        }
    }
    throw std::runtime_error("cannot open kernels.cl");
}

// состояние OpenCL: ядра, буферы частиц и всё для обратного копирования
struct Gpu {
    cl::Platform platform;
    cl::Device device;
    cl::Context context;
    cl::Program program;
    cl::CommandQueue queue;
    cl::Kernel k_density, k_forces, k_positions;
    cl::Buffer d_pos, d_vel, d_force, d_density, d_pressure;
    // закреплённый (pinned) буфер для асинхронного чтения позиций:
    // копирование через PCIe идёт параллельно с отрисовкой кадра,
    // иначе ожидание копии добавляло бы ~1 мс к каждому кадру
    cl::Buffer d_pinned;
    cl_float2* pinned = nullptr;
    cl::Event read_ev;
    bool read_pending = false;
    int n = 0;
};

// инициализация OpenCL и создание ядер
Gpu init_gpu() {
    std::vector<cl::Platform> platforms;
    cl::Platform::get(&platforms);
    if (platforms.empty()) {
        throw std::runtime_error("Unable to find OpenCL platforms");
    }
    cl::Platform platform = platforms[0];
    std::clog << "Platform name: " << platform.getInfo<CL_PLATFORM_NAME>() << '\n';
    cl_context_properties properties[] =
        { CL_CONTEXT_PLATFORM, (cl_context_properties)platform(), 0};
    cl::Context context(CL_DEVICE_TYPE_GPU, properties);
    std::vector<cl::Device> devices = context.getInfo<CL_CONTEXT_DEVICES>();
    cl::Device device = devices[0];
    std::clog << "Device name: " << device.getInfo<CL_DEVICE_NAME>() << '\n';
    cl::Program program(context, read_kernels());
    // компилируем ядра; если ошибка — печатаем лог компиляции
    try {
        program.build(devices);
    } catch (const cl::Error&) {
        for (const auto& d : devices) {
            std::cerr << program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(d);
        }
        throw;
    }
    cl::CommandQueue queue(context, device);
    Gpu gpu;
    gpu.platform = platform;
    gpu.device = device;
    gpu.context = context;
    gpu.program = program;
    gpu.queue = queue;
    gpu.k_density = cl::Kernel(program, "density_pressure");
    gpu.k_forces = cl::Kernel(program, "forces");
    gpu.k_positions = cl::Kernel(program, "positions");
    return gpu;
}

// загружаем текущие частицы на видеокарту (при старте и рестарте)
void upload_particles(Gpu& gpu) {
    const int n = int(particles.size());
    // если ещё не дочитали позиции предыдущего кадра — дожидаемся
    if (gpu.read_pending) {
        gpu.read_ev.wait();
        gpu.read_pending = false;
    }
    if (gpu.n != n) {
        // число частиц изменилось — пересоздаём все буферы
        if (gpu.pinned) {
            gpu.queue.enqueueUnmapMemObject(gpu.d_pinned, gpu.pinned);
            gpu.pinned = nullptr;
        }
        gpu.d_pos = cl::Buffer(gpu.context, CL_MEM_READ_WRITE, n*sizeof(cl_float2));
        gpu.d_vel = cl::Buffer(gpu.context, CL_MEM_READ_WRITE, n*sizeof(cl_float2));
        gpu.d_force = cl::Buffer(gpu.context, CL_MEM_READ_WRITE, n*sizeof(cl_float2));
        gpu.d_density = cl::Buffer(gpu.context, CL_MEM_READ_WRITE, n*sizeof(float));
        gpu.d_pressure = cl::Buffer(gpu.context, CL_MEM_READ_WRITE, n*sizeof(float));
        gpu.d_pinned = cl::Buffer(gpu.context, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR,
                                  n*sizeof(cl_float2));
        // отображаем pinned-буфер в память процесса один раз и держим
        gpu.pinned = static_cast<cl_float2*>(gpu.queue.enqueueMapBuffer(
            gpu.d_pinned, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE, 0, n*sizeof(cl_float2)));
        gpu.n = n;
    }
    // перекладываем позиции и скорости в плоские массивы и копируем на GPU
    std::vector<cl_float2> pos(n), vel(n);
    for (int i=0; i<n; ++i) {
        pos[i].s[0] = particles[i].position(0);
        pos[i].s[1] = particles[i].position(1);
        vel[i].s[0] = particles[i].velocity(0);
        vel[i].s[1] = particles[i].velocity(1);
    }
    cl::copy(gpu.queue, pos.begin(), pos.end(), gpu.d_pos);
    cl::copy(gpu.queue, vel.begin(), vel.end(), gpu.d_vel);
    particles_dirty = false;
}

// размер рабочей группы: 256 потоков
constexpr int lsize = 256;

// ставим в очередь три ядра одного шага симуляции
void enqueue_step(Gpu& gpu, int n) {
    // число потоков округляем вверх до кратного размеру группы
    const int global = ((n + lsize - 1)/lsize)*lsize;
    const float h2 = kernel_radius*kernel_radius;
    gpu.k_density.setArg(0, gpu.d_pos);
    gpu.k_density.setArg(1, gpu.d_density);
    gpu.k_density.setArg(2, gpu.d_pressure);
    gpu.k_density.setArg(3, n);
    gpu.k_density.setArg(4, h2);
    gpu.k_density.setArg(5, particle_mass*poly6);
    gpu.k_density.setArg(6, gas_const);
    gpu.k_density.setArg(7, rest_density);
    gpu.k_density.setArg(8, cl::Local(lsize*sizeof(cl_float2)));
    gpu.queue.enqueueNDRangeKernel(gpu.k_density, cl::NullRange,
                                   cl::NDRange(global), cl::NDRange(lsize));
    gpu.k_forces.setArg(0, gpu.d_pos);
    gpu.k_forces.setArg(1, gpu.d_vel);
    gpu.k_forces.setArg(2, gpu.d_density);
    gpu.k_forces.setArg(3, gpu.d_pressure);
    gpu.k_forces.setArg(4, gpu.d_force);
    gpu.k_forces.setArg(5, n);
    gpu.k_forces.setArg(6, kernel_radius);
    gpu.k_forces.setArg(7, particle_mass);
    gpu.k_forces.setArg(8, spiky_grad);
    gpu.k_forces.setArg(9, visc_const);
    gpu.k_forces.setArg(10, visc_laplacian);
    cl_float2 gravity;
    gravity.s[0] = G(0);
    gravity.s[1] = G(1);
    gpu.k_forces.setArg(11, gravity);
    gpu.k_forces.setArg(12, cl::Local(lsize*sizeof(cl_float2)));
    gpu.k_forces.setArg(13, cl::Local(lsize*sizeof(cl_float2)));
    gpu.k_forces.setArg(14, cl::Local(lsize*sizeof(float)));
    gpu.k_forces.setArg(15, cl::Local(lsize*sizeof(float)));
    gpu.queue.enqueueNDRangeKernel(gpu.k_forces, cl::NullRange,
                                   cl::NDRange(global), cl::NDRange(lsize));
    gpu.k_positions.setArg(0, gpu.d_pos);
    gpu.k_positions.setArg(1, gpu.d_vel);
    gpu.k_positions.setArg(2, gpu.d_force);
    gpu.k_positions.setArg(3, gpu.d_density);
    gpu.k_positions.setArg(4, n);
    gpu.k_positions.setArg(5, 0.0008f);
    gpu.k_positions.setArg(6, kernel_radius);
    gpu.k_positions.setArg(7, -0.5f);
    gpu.k_positions.setArg(8, float(window_width));
    gpu.k_positions.setArg(9, float(window_height));
    gpu.queue.enqueueNDRangeKernel(gpu.k_positions, cl::NullRange,
                                   cl::NDRange(global), cl::NDRange(lsize));
}

// блокирующее чтение позиций обратно (используется в bench и verify)
void copy_positions_back(Gpu& gpu, int n) {
    std::vector<cl_float2> pos(n);
    cl::copy(gpu.queue, gpu.d_pos, pos.begin(), pos.end());
    for (int i=0; i<n; ++i) {
        particles[i].position = vec2{pos[i].s[0], pos[i].s[1]};
    }
}

Gpu gpu;
bool gpu_initialized = false;

// отрисовка кадра: просто точки в позициях частиц
void on_display() {
    if (no_screen) { glBindFramebuffer(GL_FRAMEBUFFER,fbo); }
    glClear(GL_COLOR_BUFFER_BIT);
    glLoadIdentity();
    gluOrtho2D(0, window_width, 0, window_height);
    glColor4f(0.2f, 0.6f, 1.0f, 1);
    glBegin(GL_POINTS);
    for (const auto& particle : particles) {
        glVertex2f(particle.position(0), particle.position(1));
    }
    glEnd();
    // на кадре 300 сохраняем снимок своего фреймбуфера в out.ppm,
    // чтобы было можно сравнить картинки CPU и GPU
    static int frame_no = 0;
    if (++frame_no == 300) {
        std::vector<unsigned char> rgba(window_width*window_height*4);
        glReadPixels(0, 0, window_width, window_height, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
        std::ofstream out("out.ppm", std::ios::binary);
        out << "P6\n" << window_width << ' ' << window_height << "\n255\n";
        // в OpenGL строки идут снизу вверх, переворачиваем
        for (int j=window_height-1; j>=0; --j) {
            for (int i=0; i<window_width; ++i) {
                const int idx = (j*window_width+i)*4;
                out.put(char(rgba[idx]));
                out.put(char(rgba[idx+1]));
                out.put(char(rgba[idx+2]));
            }
        }
        std::clog << "Snapshot written to out.ppm" << std::endl;
    }
    glutSwapBuffers();
    if (no_screen) { glReadBuffer(GL_RENDERBUFFER); }
    recorder.record_frame();
    if (no_screen) { glBindFramebuffer(GL_FRAMEBUFFER,0); }
}

// кадр процессорной симуляции
void on_idle_cpu() {
    if (particles.empty()) { generate_particles(); }
    using std::chrono::duration_cast;
    using std::chrono::seconds;
    using std::chrono::microseconds;
    auto t0 = clock_type::now();
    compute_density_and_pressure();
    compute_forces();
    compute_positions();
    auto t1 = clock_type::now();
    auto dt = duration_cast<float_duration>(t1-t0).count();
    std::clog
        << std::setw(20) << dt
        << std::setw(20) << 1.f/dt
        << std::endl;
    glutPostRedisplay();
}

// кадр симуляции на видеокарте
void on_idle_gpu() {
    if (particles.empty()) { generate_particles(); }
    if (!gpu_initialized) { gpu = init_gpu(); gpu_initialized = true; }
    const int n = int(particles.size());
    if (particles_dirty || gpu.n != n) { upload_particles(gpu); }
    // забираем позиции предыдущего кадра: асинхронное чтение уже прошло,
    // пока тот кадр рисовался, поэтому ждать PCIe внутри кадра не нужно
    if (gpu.read_pending) {
        gpu.read_ev.wait();
        for (int i=0; i<n; ++i) {
            particles[i].position = vec2{gpu.pinned[i].s[0], gpu.pinned[i].s[1]};
        }
        gpu.read_pending = false;
    }
    using std::chrono::duration_cast;
    using std::chrono::seconds;
    using std::chrono::microseconds;
    auto t0 = clock_type::now();
    enqueue_step(gpu, n);
    // запускаем асинхронное чтение позиций в pinned-буфер: оно перекроется
    // с отрисовкой этого кадра
    gpu.queue.enqueueReadBuffer(gpu.d_pos, CL_FALSE, 0, n*sizeof(cl_float2),
                                gpu.pinned, nullptr, &gpu.read_ev);
    gpu.queue.flush();
    auto t1 = clock_type::now();
    gpu.read_pending = true;
    auto dt = duration_cast<float_duration>(t1-t0).count();
    std::clog
        << std::setw(20) << dt
        << std::setw(20) << 1.f/dt
        << std::endl;
    glutPostRedisplay();
}

// пробел — заново рассыпать частицы, r — полный рестарт
void on_keyboard(unsigned char c, int x, int y) {
    switch(c) {
        case ' ':
            generate_particles();
            break;
        case 'r':
        case 'R':
            particles.clear();
            generate_particles();
            break;
    }
}

void print_column_names() {
    std::clog << std::setw(20) << "Frame duration";
    std::clog << std::setw(20) << "Frames per second";
    std::clog << '\n';
}

// замеры: среднее время кадра CPU и GPU для разного числа частиц,
// таблица в консоль и benchmark.csv (график строится plot_bench.py)
void sph_bench() {
    using std::chrono::duration_cast;
    using std::chrono::microseconds;
    // шаги сетки начальной расстановки: чем меньше шаг, тем больше частиц
    const float steps[] = {24.f, 12.f, 8.f, 6.f, 4.f};
    const int nsteps = 5;
    const int frames = 3;
    Gpu g = init_gpu();
    std::ofstream csv("benchmark.csv");
    csv << "particles,cpu_us,gpu_us,speedup\n";
    std::cout << std::setw(12) << "particles" << std::setw(15) << "CPU us/frame"
              << std::setw(15) << "GPU us/frame" << std::setw(12) << "speedup" << '\n';
    for (int si=0; si<nsteps; ++si) {
        const float step = steps[si];
        particles.clear();
        generate_particles(step);
        const int n = int(particles.size());
        // сначала CPU
        long long cpu_total = 0;
        for (int f=0; f<frames; ++f) {
            const auto t0 = clock_type::now();
            compute_density_and_pressure();
            compute_forces();
            compute_positions();
            const auto t1 = clock_type::now();
            cpu_total += duration_cast<microseconds>(t1-t0).count();
        }
        // теперь GPU из того же состояния
        upload_particles(g);
        long long gpu_total = 0;
        for (int f=0; f<frames; ++f) {
            const auto t0 = clock_type::now();
            enqueue_step(g, n);
            g.queue.flush();
            copy_positions_back(g, n);
            const auto t1 = clock_type::now();
            gpu_total += duration_cast<microseconds>(t1-t0).count();
        }
        const double cpu_avg = double(cpu_total)/frames;
        const double gpu_avg = double(gpu_total)/frames;
        csv << n << ',' << cpu_avg << ',' << gpu_avg << ',' << cpu_avg/gpu_avg << '\n';
        std::cout << std::setw(12) << n << std::setw(15) << cpu_avg
                  << std::setw(15) << gpu_avg << std::setw(12) << cpu_avg/gpu_avg << '\n';
    }
    std::clog << "Benchmark written to benchmark.csv" << std::endl;
}

// детерминированная начальная расстановка для сверки:
// фиксированное зерно ГПСЧ, чтобы CPU и GPU стартовали из одного состояния
void generate_particles_fixed() {
    particles.clear();
    std::default_random_engine prng(42);
    std::uniform_real_distribution<float> jitter(-1.f, 1.f);
    const float step = 1.5f*kernel_radius;
    for (float x=window_width*0.25f; x<window_width*0.75f; x+=step) {
        for (float y=window_height*0.20f; y<window_height*1.00f; y+=step) {
            particles.push_back(Particle(vec2{x+jitter(prng), y+jitter(prng)}));
        }
    }
}

// численная сверка: одно и то же начальное состояние прогоняется
// на CPU и GPU, сравниваются плотности, силы и позиции
void sph_verify() {
    generate_particles_fixed();
    const int n = int(particles.size());
    std::clog << "No. of particles: " << n << std::endl;
    Gpu g = init_gpu();
    // один шаг на процессоре
    compute_density_and_pressure();
    compute_forces();
    compute_positions();
    std::vector<Particle> cpu_step1 = particles;
    // тот же шаг на видеокарте из того же начального состояния
    generate_particles_fixed();
    upload_particles(g);
    enqueue_step(g, n);
    g.queue.flush();
    std::vector<float> den(n), pre(n);
    std::vector<cl_float2> frc(n), pos(n);
    cl::copy(g.queue, g.d_density, den.begin(), den.end());
    cl::copy(g.queue, g.d_pressure, pre.begin(), pre.end());
    cl::copy(g.queue, g.d_force, frc.begin(), frc.end());
    cl::copy(g.queue, g.d_pos, pos.begin(), pos.end());
    float max_den = 0, max_frc = 0, max_pos = 0;
    for (int i=0; i<n; ++i) {
        max_den = std::max(max_den, std::abs(cpu_step1[i].density - den[i])
                                    /std::max(1.f, std::abs(cpu_step1[i].density)));
        max_frc = std::max(max_frc, std::abs(cpu_step1[i].force(0) - frc[i].s[0])
                                    /std::max(1.f, std::abs(cpu_step1[i].force(0))));
        max_pos = std::max(max_pos, std::abs(cpu_step1[i].position(0) - pos[i].s[0]));
        max_pos = std::max(max_pos, std::abs(cpu_step1[i].position(1) - pos[i].s[1]));
    }
    std::clog << "step 1: max rel density diff " << max_den
              << ", max rel force diff " << max_frc
              << ", max abs position diff " << max_pos << std::endl;
    if (max_den > 1e-4f || max_frc > 1e-3f || max_pos > 1e-2f) {
        throw std::runtime_error("GPU step does not match CPU step");
    }
    // продолжаем обе симуляции ещё на несколько шагов и смотрим,
    // не разъехались ли траектории
    particles = cpu_step1;
    const int ksteps = 10;
    for (int k=1; k<ksteps; ++k) {
        compute_density_and_pressure();
        compute_forces();
        compute_positions();
    }
    std::vector<Particle> cpu_final = particles;
    for (int k=1; k<ksteps; ++k) {
        enqueue_step(g, n);
        g.queue.flush();
    }
    copy_positions_back(g, n);
    float max_drift = 0;
    for (int i=0; i<n; ++i) {
        max_drift = std::max(max_drift, std::abs(cpu_final[i].position(0) - particles[i].position(0)));
        max_drift = std::max(max_drift, std::abs(cpu_final[i].position(1) - particles[i].position(1)));
    }
    std::clog << "after " << ksteps << " steps: max abs position drift "
              << max_drift << " (kernel radius " << kernel_radius << ")" << std::endl;
    if (max_drift > kernel_radius) {
        throw std::runtime_error("GPU simulation diverged from CPU simulation");
    }
    std::clog << "Verification passed" << std::endl;
}

#ifdef _WIN32
#include <cstdlib>
// пауза перед выходом, чтобы окно консоли не захлопывалось сразу
static void pause_before_exit() {
    std::cout << "\nPress Enter to exit..." << std::flush;
    std::cin.get();
}
#endif

int main(int argc, char* argv[]) {
#ifdef _WIN32
    std::atexit(pause_before_exit);
#endif
    // разбираем режим запуска: cpu / gpu / bench / verify
    std::string mode = "cpu";
    if (argc == 2) {
        mode = argv[1];
        for (size_t i=0; i<mode.size(); ++i) { mode[i] = std::tolower(mode[i]); }
    }
    // bench и verify работают без окна
    if (mode == "bench" || mode == "verify") {
        try {
            if (mode == "bench") { sph_bench(); }
            else { sph_verify(); }
        } catch (const cl::Error& err) {
            std::cerr << "OpenCL error in " << err.what() << '(' << err.err() << ")\n";
            return 1;
        } catch (const std::exception& err) {
            std::cerr << err.what() << std::endl;
            return 1;
        }
        return 0;
    }
    // оконный режим
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA | GLUT_DEPTH | GLUT_MULTISAMPLE);
    glutInitWindowSize(window_width, window_height);
    glutInit(&argc, argv);
    glutCreateWindow("SPH");
    glutDisplayFunc(on_display);
    glutReshapeFunc(on_reshape);
    if (mode == "gpu") { glutIdleFunc(on_idle_gpu); }
    else { glutIdleFunc(on_idle_cpu); }
    glutKeyboardFunc(on_keyboard);
    glewInit();
    init_opengl(kernel_radius);
    print_column_names();
    glutMainLoop();
    return 0;
}