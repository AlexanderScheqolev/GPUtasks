// Задача 3. Упаковка потока данных: из массива случайных чисел оставляем
// только положительные, порядок сохраняем. Схема map -> scan -> scatter
// со слайда 23 презентации gpc-03, всё считается на видеокарте.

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

#include "filter.hh"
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
void print(const char* name, std::array<duration,5> dt) {
    using namespace std::chrono;
    std::cout << std::setw(19) << name;
    for (size_t i=0; i<5; ++i) {
        std::stringstream tmp;
        tmp << duration_cast<microseconds>(dt[i]).count() << "us";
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

// рекурсивное сканирование (перенесено из задачи 2), все уровни на GPU.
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

// фильтрация: оставляем только положительные числа
void profile_filter(int n, OpenCL& opencl) {
    std::vector<float> input = random_std_vector<float>(n);
    // результат заранее неизвестной длины, поэтому просто резервируем место
    // (в шаблоне тут ошибочно создавалось n нулей — размеры бы не сошлись)
    std::vector<float> result, expected_result;
    result.reserve(n);
    expected_result.reserve(n);
    opencl.queue.flush();
    cl::Kernel mark(opencl.program, "mark_positive");
    cl::Kernel scatter(opencl.program, "scatter");
    // процессорная фильтрация для проверки
    auto t0 = clock_type::now();
    filter(input, expected_result, [] (float x) { return x > 0; });
    auto t1 = clock_type::now();
    // буферы: вход, маска, префиксные суммы маски, результат
    cl::Buffer d_input(opencl.queue, input.begin(), input.end(), true);
    cl::Buffer d_flags(opencl.context, CL_MEM_READ_WRITE, n*sizeof(float));
    cl::Buffer d_incl(opencl.context, CL_MEM_READ_WRITE, n*sizeof(float));
    cl::Buffer d_result(opencl.context, CL_MEM_READ_WRITE, n*sizeof(float));
    mark.setArg(0, d_input);
    mark.setArg(1, d_flags);
    mark.setArg(2, n);
    scatter.setArg(0, d_input);
    scatter.setArg(1, d_flags);
    scatter.setArg(2, d_incl);
    scatter.setArg(3, d_result);
    scatter.setArg(4, n);
    opencl.queue.flush();
    auto t2 = clock_type::now();
    const int nb = (n + lsize - 1)/lsize;
    // 1) map: помечаем положительные единицей, остальные нулём
    opencl.queue.enqueueNDRangeKernel(mark, cl::NullRange,
                                      cl::NDRange(nb*lsize), cl::NDRange(lsize));
    // 2) scan: включительное сканирование маски
    enqueue_scan(opencl, d_flags, d_incl, n);
    // 3) scatter: раскладываем выбранные элементы по своим местам
    opencl.queue.enqueueNDRangeKernel(scatter, cl::NullRange,
                                      cl::NDRange(nb*lsize), cl::NDRange(lsize));
    opencl.queue.flush();
    auto t3 = clock_type::now();
    // сколько элементов выбрано — это последняя префиксная сумма;
    // она посчитана на видеокарте, процессор только читает один скаляр
    float count = 0;
    opencl.queue.enqueueReadBuffer(d_incl, CL_TRUE, (n-1)*sizeof(float),
                                   sizeof(float), &count);
    const int nselected = int(count);
    result.resize(nselected);
    cl::copy(opencl.queue, d_result, result.begin(), result.begin()+nselected);
    auto t4 = clock_type::now();
    // порядок элементов сохранён сканированием, поэтому сравниваем точно
    verify_vector(expected_result, result);
    print("filter", {t1-t0,t4-t1,t2-t1,t3-t2,t4-t3});
}

void opencl_main(OpenCL& opencl) {
    using namespace std::chrono;
    print_column_names();
    profile_filter(1024*1024, opencl);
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