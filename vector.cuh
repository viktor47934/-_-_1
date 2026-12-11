#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>
#include <type_traits>
inline void check(cudaError_t e) { if(e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
template<class T> class Data {
 std::size_t size_{}; T* data_{};
public:
 explicit Data(std::size_t n):size_(n) { if(n > SIZE_MAX/sizeof(T)) throw std::length_error("size"); if(n) check(cudaMalloc(reinterpret_cast<void**>(&data_), n*sizeof(T))); }
 ~Data(){ if(data_) cudaFree(data_); }
 Data(const Data& o):Data(o.size_) { if(size_) check(cudaMemcpy(data_,o.data_,size_*sizeof(T),cudaMemcpyDeviceToDevice)); }
 Data(Data&& o) noexcept: size_(std::exchange(o.size_,0)),data_(std::exchange(o.data_,nullptr)) {}
 Data& operator=(const Data& o){ if(this!=&o){ Data tmp(o); swap(tmp); } return *this; }
 Data& operator=(Data&& o) noexcept { if(this!=&o){ Data tmp(std::move(o)); swap(tmp); } return *this; }
 void swap(Data& o) noexcept { std::swap(size_,o.size_); std::swap(data_,o.data_); }
 T* data(){return data_;} const T* data() const{return data_;}
 std::size_t size() const{return size_;}
 void copy_to_host(T* p) const {if(size_) check(cudaMemcpy(p,data_,size_*sizeof(T),cudaMemcpyDeviceToHost));}
 void copy_from_host(const T* p){if(size_) check(cudaMemcpy(data_,p,size_*sizeof(T),cudaMemcpyHostToDevice));}
};
template<class T> class VectorView {
 T* data_; std::size_t size_;
public:
 __host__ __device__ VectorView(T* p,std::size_t n):data_(p),size_(n){}
 __host__ __device__ std::size_t size() const{return size_;}
 __device__ T& operator[](std::size_t i){return data_[i];}
 __device__ const T& operator[](std::size_t i) const{return data_[i];}
 __device__ T& operator()(std::size_t i){return (*this)[i];}
 __device__ const T& operator()(std::size_t i) const{return (*this)[i];}
};
static_assert(std::is_trivially_copyable_v<VectorView<float>>);
template<class T> class Vector {
 std::shared_ptr<Data<T>> data_; VectorView<T> view_;
public:
 explicit Vector(std::size_t n):data_(std::make_shared<Data<T>>(n)),view_(data_->data(),n){}
 std::size_t size() const{return view_.size();}
 Data<T>& data(){return *data_;} const Data<T>& data() const{return *data_;}
 VectorView<T>& view(){return view_;} const VectorView<T>& view() const{return view_;}
};
template<class T> __global__ void kernel_vecadd(const VectorView<T> a,const VectorView<T> b,VectorView<T> c){
 for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<c.size();i+=std::size_t(gridDim.x)*blockDim.x) c[i]=a[i]+b[i];
}
template<class T> void add_into(const Vector<T>& a,const Vector<T>& b,Vector<T>& c){
 if(a.size()!=b.size() || a.size()!=c.size()) throw std::invalid_argument("size mismatch");
 if(!a.size()) return;
 constexpr unsigned threads=128; auto blocks=(a.size()-1)/threads+1;
 kernel_vecadd<<<static_cast<unsigned>(blocks>65535?65535:blocks),threads>>>(a.view(),b.view(),c.view()); check(cudaGetLastError());
}
template<class T> Vector<T> operator+(const Vector<T>& a,const Vector<T>& b){if(a.size()!=b.size()) throw std::invalid_argument("size mismatch"); Vector<T> c(a.size()); add_into(a,b,c); return c;}
