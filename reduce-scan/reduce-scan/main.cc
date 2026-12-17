// Задача 2. Редукция (сумма всех элементов) и включительное сканирование
// (префиксные суммы). Оба алгоритма целиком на видеокарте: процессор
// только читает готовый результат для проверки (вариант со слайдов gpc-03).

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

#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "linear-algebra.hh"
#include "reduce-scan.hh"

using clock_type = std::chrono::high_resolution_clock;
using duration = clock_type::duration;
using time_point = clock_type::time_point;

// пропускная способность в ГБ/с
double bandwidth(int n, time_point t0, time_point t1) {
    using namespace std::chrono;
    const auto dt = duration_cast<microseconds>(t1-t0).count();
    if (dt == 0) { return 0; }
    return ((n+n+n)*sizeof(float)*1e-9)/(dt*1e-6);
}

// печать одной строки таблицы с временами
void print(const char* name, std::array<duration,5> dt, std::array<double,2> bw) {
    using namespace std::chrono;
    std::cout << std::setw(19) << name;
    for (size_t i=0; i<5; ++i) {
        std::stringstream tmp;
        tmp << duration_cast<microseconds>(dt[i]).count() << "us";
        std::cout << std::setw(20) << tmp.str();
    }
    for (size_t i=0; i<2; ++i) {
        std::stringstream tmp;
        tmp << bw[i] << "GB/s";
        std::cout << std::setw(20) << tmp.str();
    }
    std::cout << '\n';
}

// шапка таблицы
void print_column_names() {
    std::cout << std::setw(19) << "function";
    std::cout << std::setw(20) << "OpenMP";
    std::cout << std::setw(20) << "OpenCL total";
    std::cout << std::setw(20) << "OpenCL copy-in";
    std::cout << std::setw(20) << "OpenCL kernel";
    std::cout << std::setw(20) << "OpenCL copy-out";
    std::cout << std::setw(20) << "OpenMP bandwidth";
    std::cout << std::setw(20) << "OpenCL bandwidth";
    std::cout << '\n';
}

// всё для работы с OpenCL в одной структуре
struct OpenCL {
    cl::Platform platform;
    cl::Device device;
    cl::Context context;
    cl::Program program;
    cl::CommandQueue queue;
};

// размер рабочей группы: 256 потоков
constexpr int lsize = 256;

// сумма всех элементов массива (редукция)
void profile_reduce(int n, OpenCL& opencl) {
    auto a = random_vector<float>(n);
    float result = 0, expected_result = 0;
    opencl.queue.flush();
    cl::Kernel kernel(opencl.program, "reduce");
    // процессорная сумма для проверки
    auto t0 = clock_type::now();
    expected_result = reduce(a);
    auto t1 = clock_type::now();
    cl::Buffer d_a(opencl.queue, begin(a), end(a), true);
    // два прохода одного ядра: первый даёт 1024 частичных суммы (по одной
    // на группу), второй одной группой сворачивает их прямо на видеокарте,
    // процессор ничего не досчитывает
    const int ngroups = 1024;
    cl::Buffer d_b(opencl.context, CL_MEM_READ_WRITE, ngroups*sizeof(float));
    cl::Buffer d_result(opencl.context, CL_MEM_READ_WRITE, sizeof(float));
    kernel.setArg(0, d_a);
    kernel.setArg(1, d_b);
    kernel.setArg(2, d_result);
    kernel.setArg(3, n);
    kernel.setArg(4, cl::Local(lsize*sizeof(float)));
    opencl.queue.flush();
    auto t2 = clock_type::now();
    // проход 1: 1024 групп по 256 потоков
    opencl.queue.enqueueNDRangeKernel(kernel, cl::NullRange,
                                      cl::NDRange(ngroups*lsize), cl::NDRange(lsize));
    // проход 2: одна группа сворачивает массив частичных сумм
    kernel.setArg(0, d_b);
    kernel.setArg(3, ngroups);
    opencl.queue.enqueueNDRangeKernel(kernel, cl::NullRange,
                                      cl::NDRange(lsize), cl::NDRange(lsize));
    opencl.queue.flush();
    auto t3 = clock_type::now();
    // с видеокарты приходит уже готовый скаляр
    cl::copy(opencl.queue, d_result, &result, &result+1);
    auto t4 = clock_type::now();
    // сумма 10M float считается в разном порядке на CPU и GPU,
    // поэтому сравниваем с относительным допуском 1e-4
    const float eps = 1e-4f*std::abs(expected_result);
    if (std::abs(expected_result - result) > eps) {
        std::stringstream msg;
        msg << "Bad reduce value: expected=" << expected_result
            << ", actual=" << result;
        throw std::runtime_error(msg.str());
    }
    // bandwidth() считает трафик как 3*n float, поэтому передаём n/3,
    // чтобы в таблицу попал реальный трафик
    print("reduce",
          {t1-t0,t4-t1,t2-t1,t3-t2,t4-t3},
          {bandwidth(n/3, t0, t1), bandwidth(n/3, t2, t3)});
}

// рекурсивное сканирование, все уровни считаются на видеокарте.
// если массив влезает в одну группу — сканируем её одним ядром,
// иначе: сканируем блоки -> рекурсивно сканируем суммы блоков ->
// прибавляем к каждому блоку сумму всех предыдущих блоков
void enqueue_scan(OpenCL& opencl, cl::Buffer& d_a, cl::Buffer& d_result, int n) {
    if (n <= lsize) {
        cl::Kernel kernel(opencl.program, "scan_small");
        kernel.setArg(0, d_a);
        kernel.setArg(1, d_result);
        kernel.setArg(2, n);
        kernel.setArg(3, cl::Local(lsize*sizeof(float)));
        opencl.queue.enqueueNDRangeKernel(kernel, cl::NullRange,
                                          cl::NDRange(lsize), cl::NDRange(lsize));
        return;
    }
    const int nb = (n + lsize - 1)/lsize;
    cl::Buffer d_sums(opencl.context, CL_MEM_READ_WRITE, nb*sizeof(float));
    cl::Buffer d_scanned(opencl.context, CL_MEM_READ_WRITE, nb*sizeof(float));
    // шаг 1: сканируем каждый блок, суммы блоков складываем в d_sums
    cl::Kernel k1(opencl.program, "scan_blocks");
    k1.setArg(0, d_a);
    k1.setArg(1, d_result);
    k1.setArg(2, d_sums);
    k1.setArg(3, n);
    k1.setArg(4, cl::Local(lsize*sizeof(float)));
    opencl.queue.enqueueNDRangeKernel(k1, cl::NullRange,
                                      cl::NDRange(nb*lsize), cl::NDRange(lsize));
    // шаг 2: рекурсивно сканируем массив сумм блоков
    enqueue_scan(opencl, d_sums, d_scanned, nb);
    // шаг 3: прибавляем смещения
    cl::Kernel k3(opencl.program, "scan_add_offsets");
    k3.setArg(0, d_result);
    k3.setArg(1, d_scanned);
    k3.setArg(2, n);
    opencl.queue.enqueueNDRangeKernel(k3, cl::NullRange,
                                      cl::NDRange(nb*lsize), cl::NDRange(lsize));
}

// включительное сканирование: result[i] = a[0] + ... + a[i]
void profile_scan_inclusive(int n, OpenCL& opencl) {
    auto a = random_vector<float>(n);
    Vector<float> result(a), expected_result(a);
    opencl.queue.flush();
    // процессорная версия для проверки
    auto t0 = clock_type::now();
    scan_inclusive(expected_result);
    auto t1 = clock_type::now();
    cl::Buffer d_a(opencl.queue, begin(a), end(a), true);
    cl::Buffer d_result(opencl.context, CL_MEM_READ_WRITE, n*sizeof(float));
    opencl.queue.flush();
    auto t2 = clock_type::now();
    enqueue_scan(opencl, d_a, d_result, n);
    opencl.queue.flush();
    auto t3 = clock_type::now();
    cl::copy(opencl.queue, d_result, begin(result), end(result));
    auto t4 = clock_type::now();
    // префиксные суммы вырастают до ~5e6, и округления float32 у CPU и GPU
    // расходятся, поэтому проверяем каждый элемент с относительным допуском
    float max_rel = 0;
    for (int i=0; i<n; ++i) {
        const float diff = std::abs(expected_result(i) - result(i));
        const float tol = 1e-3f*std::max(1.f, std::abs(expected_result(i)));
        if (diff > tol) {
            std::stringstream msg;
            msg << "Bad scan value at " << i << ": expected=" << expected_result(i)
                << ", actual=" << result(i);
            throw std::runtime_error(msg.str());
        }
        max_rel = std::max(max_rel, diff/std::max(1.f, std::abs(expected_result(i))));
    }
    std::clog << "scan max relative difference: " << max_rel << '\n';
    print("scan-inclusive",
          {t1-t0,t4-t1,t2-t1,t3-t2,t4-t3},
          {bandwidth(n/3, t0, t1), bandwidth(n/3, t2, t3)});
}

void opencl_main(OpenCL& opencl) {
    using namespace std::chrono;
    print_column_names();
    profile_reduce(1024*1024*10, opencl);
    profile_scan_inclusive(1024*1024*10, opencl);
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

#ifdef _WIN32
#include <cstdlib>
// пауза перед выходом, чтобы окно консоли не захлопывалось сразу
static void pause_before_exit() {
    std::cout << "\nPress Enter to exit..." << std::flush;
    std::cin.get();
}
#endif

int main() {
#ifdef _WIN32
    std::atexit(pause_before_exit);
#endif
    try {
        // ищем OpenCL-платформы
        std::vector<cl::Platform> platforms;
        cl::Platform::get(&platforms);
        if (platforms.empty()) {
            std::cerr << "Unable to find OpenCL platforms\n";
            return 1;
        }
        cl::Platform platform = platforms[0];
        std::clog << "Platform name: " << platform.getInfo<CL_PLATFORM_NAME>() << '\n';
        // создаём контекст на видеокарте
        cl_context_properties properties[] =
            { CL_CONTEXT_PLATFORM, (cl_context_properties)platform(), 0};
        cl::Context context(CL_DEVICE_TYPE_GPU, properties);
        // берём первое устройство контекста
        std::vector<cl::Device> devices = context.getInfo<CL_CONTEXT_DEVICES>();
        cl::Device device = devices[0];
        std::clog << "Device name: " << device.getInfo<CL_DEVICE_NAME>() << '\n';
        cl::Program program(context, read_kernels());
        // компилируем ядра; если ошибка — печатаем лог компиляции
        try {
            program.build(devices);
        } catch (const cl::Error& err) {
            for (const auto& device : devices) {
                std::string log = program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(device);
                std::cerr << log;
            }
            throw;
        }
        cl::CommandQueue queue(context, device);
        OpenCL opencl{platform, device, context, program, queue};
        opencl_main(opencl);
    } catch (const cl::Error& err) {
        std::cerr << "OpenCL error in " << err.what() << '(' << err.err() << ")\n";
        return 1;
    } catch (const std::exception& err) {
        std::cerr << err.what() << std::endl;
        return 1;
    }
    return 0;
}