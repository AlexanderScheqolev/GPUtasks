// Задача 4. Трассировка лучей.
// CPU-версия — из шаблона курса, GPU-версия написана на OpenCL:
// один поток видеокарты считает один пиксель (100 сэмплов на пиксель).
// Режимы запуска: без аргументов — CPU, "gpu" — видеокарта,
// "bench" — таблица времён кадра для разных размеров картинки.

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
#include <stdexcept>
#include <string>
#include <vector>

#include "color.hh"
#include "ray.hh"
#include "scene.hh"
#include "theora.hh"
#include "vector.hh"
#include "random.hh"

using uniform_distribution = std::uniform_real_distribution<float>;
using color = Color<float>;
using object_ptr = std::unique_ptr<Object>;
using clock_type = std::chrono::high_resolution_clock;
using duration = clock_type::duration;
using time_point = clock_type::time_point;

// трассировка одного луча на процессоре (версия из шаблона)
vec trace(ray r, const Object_group& objects) {
    float factor = 1;
    const int max_depth = 50;
    int depth=0;
    for (; depth<max_depth; ++depth) {
        if (Hit hit = objects.hit(r, 1e-3f, std::numeric_limits<float>::max())) {
            // попали в объект: луч рассеивается в случайную сторону,
            // и половина света теряется
            r = ray(hit.point, hit.normal + random_in_unit_sphere());
            factor *= 0.5f;
        } else {
            break;
        }
    }
    // ни во что не попали — цвет неба: градиент по вертикали
    float t = 0.5f*(unit(r.direction())(1) + 1.0f);
    return factor*((1.0f-t)*vec(1.0f, 1.0f, 1.0f) + t*vec(0.5f, 0.7f, 1.0f));
}

void print_column_names(const char* version) {
    std::cout << std::setw(20) << "Time step";
    std::cout << std::setw(20) << "No. of steps";
    std::cout << std::setw(20) << version << " time";
    std::cout << '\n';
}

// рендер 60 кадров на процессоре (шаблон)
void ray_tracing_cpu() {
    using std::chrono::duration_cast;
    using std::chrono::seconds;
    using std::chrono::microseconds;
    int nx = 600, ny = 400, nrays = 100;
    Pixel_matrix<float> pixels(nx,ny);
    thx::screen_recorder recorder("out.ogv", nx,ny);
    // сцена: маленькая сфера и огромная сфера-пол под ней
    Object_group objects;
    objects.add(object_ptr(new Sphere(vec(0.f,0.f,-1.f),0.5f)));
    objects.add(object_ptr(new Sphere(vec(0.f,-1000.5f,-1.f),1000.f)));
    Camera camera;
    uniform_distribution distribution(0.f,1.f);
    float gamma = 2;
    const int max_time_step = 60;
    print_column_names("OpenMP");
    duration total_time = duration::zero();
    for (int time_step=1; time_step<=max_time_step; ++time_step) {
        auto t0 = clock_type::now();
        #pragma omp parallel for collapse(2) schedule(dynamic,1)
        for (int j=0; j<ny; ++j) {
            for (int i=0; i<nx; ++i) {
                vec sum;
                // nrays случайных лучей на пиксель — сглаживание
                for (int k=0; k<nrays; ++k) {
                    float u = (i + distribution(prng)) / nx;
                    float v = (j + distribution(prng)) / ny;
                    sum += trace(camera.make_ray(u,v),objects);
                }
                sum /= float(nrays);
                sum = pow(sum,1.f/gamma); // гамма-коррекция
                pixels(i,j) = to_color(sum);
            }
        }
        auto t1 = clock_type::now();
        const auto dt = duration_cast<microseconds>(t1-t0);
        total_time += dt;
        std::clog
            << std::setw(20) << time_step
            << std::setw(20) << max_time_step
            << std::setw(20) << dt.count()
            << std::endl;
        // сохраняем кадр в ppm и в видео
        std::ofstream out("out.ppm");
        out << pixels;
        recorder.record_frame(pixels);
        // каждый кадр камера немного отъезжает назад
        camera.move(vec{0.f,0.f,0.1f});
    }
    std::clog << "Ray-tracing time: " << duration_cast<seconds>(total_time).count()
        << "s" << std::endl;
    std::clog << "Movie time: " << max_time_step/60.f << "s" << std::endl;
}

// исходник ядра для видеокарты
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

// состояние OpenCL плюс буфер со сферами сцены
struct Gpu {
    cl::Platform platform;
    cl::Device device;
    cl::Context context;
    cl::Program program;
    cl::CommandQueue queue;
    cl::Kernel kernel;
    cl::Buffer d_spheres;
};

// инициализация OpenCL и загрузка сфер на видеокарту
Gpu init_gpu(const std::vector<Sphere>& objects) {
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
    // компилируем ядро; если ошибка — печатаем лог компиляции
    try {
        program.build(devices);
    } catch (const cl::Error&) {
        for (const auto& d : devices) {
            std::cerr << program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(d);
        }
        throw;
    }
    cl::CommandQueue queue(context, device);
    cl::Kernel kernel(program, "ray_tracing_kernel");
    // сферы передаём как float4: (центр, радиус)
    std::vector<cl_float4> spheres(objects.size());
    for (size_t i=0; i<objects.size(); ++i) {
        spheres[i].s[0] = objects[i].origin()(0);
        spheres[i].s[1] = objects[i].origin()(1);
        spheres[i].s[2] = objects[i].origin()(2);
        spheres[i].s[3] = objects[i].radius();
    }
    cl::Buffer d_spheres(queue, spheres.begin(), spheres.end(), true);
    return Gpu{platform, device, context, program, queue, kernel, d_spheres};
}

// параметры камеры берём из самого класса Camera: строим три луча
// (в углы обзора) и восстанавливаем по ним lower_left_corner, horizontal
// и vertical. так не нужно дублировать формулы из scene.hh, и движение
// камеры (camera.move) учитывается автоматически
void camera_params(const Camera& camera, cl_float4& llc, cl_float4& horizontal,
                   cl_float4& vertical, cl_float4& origin) {
    const ray r0 = camera.make_ray(0.f, 0.f);
    const ray rx = camera.make_ray(1.f, 0.f);
    const ray ry = camera.make_ray(0.f, 1.f);
    const vec o = r0.origin();
    const vec corner = o + r0.direction();
    const vec h = rx.direction() - r0.direction();
    const vec v = ry.direction() - r0.direction();
    for (int c=0; c<3; ++c) {
        origin.s[c] = o(c);
        llc.s[c] = corner(c);
        horizontal.s[c] = h(c);
        vertical.s[c] = v(c);
    }
    origin.s[3] = llc.s[3] = horizontal.s[3] = vertical.s[3] = 0.f;
}

// рендер одного кадра на видеокарте; возвращает время ядра
// (аналог процессорного цикла рендера), копирование пикселей идёт после
duration render_gpu_frame(Gpu& gpu, Pixel_matrix<float>& pixels, const Camera& camera,
                          int nx, int ny, int nrays, cl::Buffer& d_pixels,
                          std::vector<float>& tmp, unsigned frame) {
    cl_float4 llc, horizontal, vertical, origin;
    camera_params(camera, llc, horizontal, vertical, origin);
    gpu.kernel.setArg(0, d_pixels);
    gpu.kernel.setArg(1, nx);
    gpu.kernel.setArg(2, ny);
    gpu.kernel.setArg(3, nrays);
    gpu.kernel.setArg(4, llc);
    gpu.kernel.setArg(5, horizontal);
    gpu.kernel.setArg(6, vertical);
    gpu.kernel.setArg(7, origin);
    gpu.kernel.setArg(8, gpu.d_spheres);
    gpu.kernel.setArg(9, frame);
    gpu.queue.flush();
    const auto t0 = clock_type::now();
    // по одному потоку на пиксель
    gpu.queue.enqueueNDRangeKernel(gpu.kernel, cl::NullRange,
                                   cl::NDRange(nx, ny), cl::NullRange);
    gpu.queue.flush();
    const auto t1 = clock_type::now();
    // копируем пиксели обратно и перекладываем в картинку
    cl::copy(gpu.queue, d_pixels, tmp.begin(), tmp.end());
    for (int j=0; j<ny; ++j) {
        for (int i=0; i<nx; ++i) {
            const int idx = j*nx + i;
            pixels(i,j) = to_color(vec{tmp[3*idx], tmp[3*idx+1], tmp[3*idx+2]});
        }
    }
    return t1-t0;
}

// рендер 60 кадров на видеокарте
void ray_tracing_gpu() {
    using std::chrono::duration_cast;
    using std::chrono::seconds;
    using std::chrono::microseconds;
    int nx = 600, ny = 400, nrays = 100;
    Pixel_matrix<float> pixels(nx,ny);
    thx::screen_recorder recorder("out.ogv", nx,ny);
    // та же сцена, что и в CPU-версии
    std::vector<Sphere> objects = {
        Sphere{vec(0.f,0.f,-1.f),0.5f},
        Sphere{vec(0.f,-1000.5f,-1.f),1000.f}
    };
    Camera camera;
    const int max_time_step = 60;
    Gpu gpu = init_gpu(objects);
    cl::Buffer d_pixels(gpu.context, CL_MEM_READ_WRITE, nx*ny*3*sizeof(float));
    std::vector<float> tmp(nx*ny*3);
    print_column_names("OpenCL");
    duration total_time = duration::zero();
    for (int time_step=1; time_step<=max_time_step; ++time_step) {
        const auto dt = render_gpu_frame(gpu, pixels, camera, nx, ny, nrays,
                                         d_pixels, tmp, unsigned(time_step));
        total_time += dt;
        std::clog
            << std::setw(20) << time_step
            << std::setw(20) << max_time_step
            << std::setw(20) << duration_cast<microseconds>(dt).count()
            << std::endl;
        std::ofstream out("out.ppm");
        out << pixels;
        recorder.record_frame(pixels);
        camera.move(vec{0.f,0.f,0.1f});
    }
    std::clog << "Ray-tracing time: " << duration_cast<seconds>(total_time).count()
        << "s" << std::endl;
    std::clog << "Movie time: " << max_time_step/60.f << "s" << std::endl;
}

// замеры: среднее время кадра CPU и GPU для разных размеров картинки,
// таблица в консоль и benchmark.csv (график строится plot_bench.py)
void ray_tracing_bench() {
    using std::chrono::duration_cast;
    using std::chrono::microseconds;
    // размеры картинок для замеров
    const int sizes[][2] = {{150,100}, {300,200}, {600,400}, {900,600}, {1200,800}};
    const int nsizes = 5;
    const int frames = 3, nrays = 100;
    std::vector<Sphere> objects = {
        Sphere{vec(0.f,0.f,-1.f),0.5f},
        Sphere{vec(0.f,-1000.5f,-1.f),1000.f}
    };
    Gpu gpu = init_gpu(objects);
    uniform_distribution distribution(0.f,1.f);
    std::ofstream csv("benchmark.csv");
    csv << "nx,ny,pixels,cpu_us,gpu_us,speedup\n";
    std::cout << std::setw(10) << "nx" << std::setw(10) << "ny"
              << std::setw(15) << "CPU us/frame" << std::setw(15) << "GPU us/frame"
              << std::setw(12) << "speedup" << '\n';
    for (int s=0; s<nsizes; ++s) {
        const int nx = sizes[s][0], ny = sizes[s][1];
        // сначала CPU
        Pixel_matrix<float> pixels(nx,ny);
        Object_group group;
        for (size_t i=0; i<objects.size(); ++i) {
            group.add(object_ptr(new Sphere(objects[i].origin(), objects[i].radius())));
        }
        Camera camera;
        long long cpu_total = 0;
        for (int f=0; f<frames; ++f) {
            const auto t0 = clock_type::now();
            #pragma omp parallel for collapse(2) schedule(dynamic,1)
            for (int j=0; j<ny; ++j) {
                for (int i=0; i<nx; ++i) {
                    vec sum;
                    for (int k=0; k<nrays; ++k) {
                        float u = (i + distribution(prng)) / nx;
                        float v = (j + distribution(prng)) / ny;
                        sum += trace(camera.make_ray(u,v), group);
                    }
                    sum /= float(nrays);
                    sum = pow(sum, 0.5f);
                    pixels(i,j) = to_color(sum);
                }
            }
            const auto t1 = clock_type::now();
            cpu_total += duration_cast<microseconds>(t1-t0).count();
            camera.move(vec{0.f,0.f,0.1f});
        }
        // теперь GPU на тех же кадрах
        cl::Buffer d_pixels(gpu.context, CL_MEM_READ_WRITE, nx*ny*3*sizeof(float));
        std::vector<float> tmp(nx*ny*3);
        Camera camera_gpu;
        long long gpu_total = 0;
        for (int f=0; f<frames; ++f) {
            const auto dt = render_gpu_frame(gpu, pixels, camera_gpu, nx, ny, nrays,
                                             d_pixels, tmp, unsigned(f+1));
            gpu_total += duration_cast<microseconds>(dt).count();
            camera_gpu.move(vec{0.f,0.f,0.1f});
        }
        const double cpu_avg = double(cpu_total)/frames;
        const double gpu_avg = double(gpu_total)/frames;
        csv << nx << ',' << ny << ',' << nx*ny << ','
            << cpu_avg << ',' << gpu_avg << ',' << cpu_avg/gpu_avg << '\n';
        std::cout << std::setw(10) << nx << std::setw(10) << ny
                  << std::setw(15) << cpu_avg << std::setw(15) << gpu_avg
                  << std::setw(12) << cpu_avg/gpu_avg << '\n';
    }
    std::clog << "Benchmark written to benchmark.csv" << std::endl;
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
    // разбираем режим запуска: cpu / gpu / bench
    std::string mode = "cpu";
    if (argc == 2) {
        mode = argv[1];
        for (size_t i=0; i<mode.size(); ++i) { mode[i] = std::tolower(mode[i]); }
    }
    try {
        if (mode == "gpu") { ray_tracing_gpu(); }
        else if (mode == "bench") { ray_tracing_bench(); }
        else { ray_tracing_cpu(); }
    } catch (const cl::Error& err) {
        std::cerr << "OpenCL error in " << err.what() << '(' << err.err() << ")\n";
        return 1;
    } catch (const std::exception& err) {
        std::cerr << err.what() << std::endl;
        return 1;
    }
    return 0;
}