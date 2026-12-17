// Задача 1. Линейная алгебра.
// Нужно дописать умножение матрицы на вектор и матрицы на матрицу на OpenCL
// так, чтобы они работали не медленнее процессорной версии из шаблона.
// Ниже — ядра для видеокарты и функции профилирования по образцу шаблона.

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
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>

#include "linear-algebra.hh"

using clock_type = std::chrono::high_resolution_clock;
using duration = clock_type::duration;
using time_point = clock_type::time_point;

// пропускная способность в ГБ/с (сколько данных прошло за время t1-t0)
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

// всё для работы с OpenCL в одной структуре, чтобы таскать её по функциям
struct OpenCL {
    cl::Platform platform;
    cl::Device device;
    cl::Context context;
    cl::Program program;
    cl::CommandQueue queue;
};

// поэлементное умножение двух векторов (пример из шаблона)
void profile_vector_times_vector(int n, OpenCL& opencl) {
    // случайные входные векторы
    auto a = random_vector<float>(n);
    auto b = random_vector<float>(n);
    Vector<float> result(n), expected_result(n);
    opencl.queue.flush();
    cl::Kernel kernel(opencl.program, "vector_times_vector");
    // сначала считаем на процессоре, чтобы потом было с чем сравнивать
    auto t0 = clock_type::now();
    vector_times_vector(a, b, expected_result);
    auto t1 = clock_type::now();
    // копируем входные данные на видеокарту
    cl::Buffer d_a(opencl.queue, begin(a), end(a), true);
    cl::Buffer d_b(opencl.queue, begin(b), end(b), true);
    cl::Buffer d_result(opencl.context, CL_MEM_READ_WRITE, result.size()*sizeof(float));
    kernel.setArg(0, d_a);
    kernel.setArg(1, d_b);
    kernel.setArg(2, d_result);
    opencl.queue.flush();
    auto t2 = clock_type::now();
    // запускаем ядро: по одному потоку на каждый элемент
    opencl.queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(n), cl::NullRange);
    opencl.queue.flush();
    auto t3 = clock_type::now();
    // копируем результат обратно на процессор и проверяем
    cl::copy(opencl.queue, d_result, begin(result), end(result));
    auto t4 = clock_type::now();
    verify_vector(expected_result, result);
    print("vector-times-vector",
          {t1-t0,t4-t1,t2-t1,t3-t2,t4-t3},
          {bandwidth(n+n+n, t0, t1), bandwidth(n+n+n, t2, t3)});
}

// умножение матрицы на вектор
void profile_matrix_times_vector(int n, OpenCL& opencl) {
    Matrix<float> a = random_matrix<float>(n,n);
    Vector<float> b = random_vector<float>(n);
    Vector<float> result(n), expected_result(n);
    opencl.queue.flush();
    cl::Kernel kernel(opencl.program, "matrix_times_vector");
    // процессорная версия для проверки
    auto t0 = clock_type::now();
    matrix_times_vector(a, b, expected_result);
    auto t1 = clock_type::now();
    // копируем матрицу и вектор на видеокарту
    cl::Buffer d_a(opencl.queue, begin(a), end(a), true);
    cl::Buffer d_b(opencl.queue, begin(b), end(b), true);
    cl::Buffer d_result(opencl.context, CL_MEM_READ_WRITE, result.size()*sizeof(float));
    kernel.setArg(0, d_a);
    kernel.setArg(1, d_b);
    kernel.setArg(2, d_result);
    kernel.setArg(3, n);
    // одна группа = 256 потоков и считает 4 строки результата,
    // поэтому локальной памяти нужно 4 * 256 float
    const int lsize = 256;
    const int rows_per_group = 4;
    kernel.setArg(4, cl::Local(rows_per_group*lsize*sizeof(float)));
    opencl.queue.flush();
    auto t2 = clock_type::now();
    // групп нужно ceil(n/4), в каждой по 256 потоков
    const int ngroups = (n + rows_per_group - 1)/rows_per_group;
    opencl.queue.enqueueNDRangeKernel(kernel, cl::NullRange,
                                      cl::NDRange(ngroups*lsize), cl::NDRange(lsize));
    opencl.queue.flush();
    auto t3 = clock_type::now();
    cl::copy(opencl.queue, d_result, begin(result), end(result));
    auto t4 = clock_type::now();
    // допуск 0.1, как в шаблоне для matvec: порядок суммирования у CPU и GPU
    // разный, и для float32 на сумме из 1024 произведений это нормально
    verify_vector(expected_result, result, 1e-1f);
    print("matrix-times-vector",
          {t1-t0,t4-t1,t2-t1,t3-t2,t4-t3},
          {bandwidth(n*n+n+n, t0, t1), bandwidth(n*n+n+n, t2, t3)});
}

// умножение матрицы на матрицу
void profile_matrix_times_matrix(int n, OpenCL& opencl) {
    Matrix<float> a = random_matrix<float>(n,n);
    Matrix<float> b = random_matrix<float>(n,n);
    Matrix<float> result(n,n), expected_result(n,n);
    opencl.queue.flush();
    cl::Kernel kernel(opencl.program, "matrix_times_matrix");
    // процессорная версия для проверки
    auto t0 = clock_type::now();
    matrix_times_matrix(a, b, expected_result);
    auto t1 = clock_type::now();
    // копируем обе матрицы на видеокарту
    cl::Buffer d_a(opencl.queue, begin(a), end(a), true);
    cl::Buffer d_b(opencl.queue, begin(b), end(b), true);
    cl::Buffer d_result(opencl.context, CL_MEM_READ_WRITE, result.size()*sizeof(float));
    kernel.setArg(0, d_a);
    kernel.setArg(1, d_b);
    kernel.setArg(2, d_result);
    kernel.setArg(3, n);
    // два тайла 16x16 в локальной памяти: для a и для b
    const int ts = 16;
    kernel.setArg(4, cl::Local(ts*ts*sizeof(float)));
    kernel.setArg(5, cl::Local(ts*ts*sizeof(float)));
    opencl.queue.flush();
    auto t2 = clock_type::now();
    // по одному потоку на элемент результата, группы 16x16
    opencl.queue.enqueueNDRangeKernel(kernel, cl::NullRange,
                                      cl::NDRange(n,n), cl::NDRange(ts,ts));
    opencl.queue.flush();
    auto t3 = clock_type::now();
    cl::copy(opencl.queue, d_result, begin(result), end(result));
    auto t4 = clock_type::now();
    verify_matrix(expected_result, result, 1e-1f);
    print("matrix-times-matrix",
          {t1-t0,t4-t1,t2-t1,t3-t2,t4-t3},
          {bandwidth(n*n+n*n+n*n, t0, t1), bandwidth(n*n+n*n+n*n, t2, t3)});
}

void opencl_main(OpenCL& opencl) {
    using namespace std::chrono;
    print_column_names();
    profile_vector_times_vector(1024*1024*10, opencl);
    profile_matrix_times_vector(1024*10, opencl);
    profile_matrix_times_matrix(1024, opencl);
}

// исходник ядер для видеокарты (компилируется в рантайме)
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