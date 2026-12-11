#include "vector.cuh"
#include <Eigen/Dense>
#include <benchmark/benchmark.h>
struct Event { cudaEvent_t e{}; Event(){check(cudaEventCreate(&e));} ~Event(){cudaEventDestroy(e);} Event(const Event&)=delete; };
static void GPU(benchmark::State& s){
 try { auto n=s.range(0); Vector<float> a(n),b(n),c(n); check(cudaMemset(a.data().data(),0,n*sizeof(float))); check(cudaMemset(b.data().data(),0,n*sizeof(float))); Event start,stop; add_into(a,b,c); check(cudaDeviceSynchronize());
 for(auto _:s){check(cudaEventRecord(start.e)); add_into(a,b,c); check(cudaEventRecord(stop.e)); check(cudaEventSynchronize(stop.e)); float ms; check(cudaEventElapsedTime(&ms,start.e,stop.e)); s.SetIterationTime(ms/1000.0);}
 } catch(const std::exception& e){s.SkipWithError(e.what());}
}
static void CPU(benchmark::State& s){auto n=s.range(0); Eigen::VectorXf a=Eigen::VectorXf::Zero(n),b=Eigen::VectorXf::Ones(n),c(n); for(auto _:s){c.noalias()=a+b; benchmark::DoNotOptimize(c.data()); benchmark::ClobberMemory();}}
static void sizes(benchmark::internal::Benchmark* b){for(int n=8,i=1;i<=8;++i,n*=8)b->Arg(n);}
BENCHMARK(GPU)->Apply(sizes)->UseManualTime()->Unit(benchmark::kNanosecond);
BENCHMARK(CPU)->Apply(sizes)->Unit(benchmark::kNanosecond);
BENCHMARK_MAIN();