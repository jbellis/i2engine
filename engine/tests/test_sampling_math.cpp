#include "../src/sampling_math.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

int main() {
    using namespace i2m;
    for (float v : {-100.f, -1.f, -0.f, 0.f, 1.f, 100.f}) {
        float roundtrip = ordered_u32_to_float(float_to_ordered_u32(v));
        assert(roundtrip == v && std::signbit(roundtrip) == std::signbit(v));
    }
    assert(float_to_ordered_u32(-1.f) < float_to_ordered_u32(0.f));
    assert(float_to_ordered_u32(0.f) < float_to_ordered_u32(1.f));
    std::array<float, 5> z{2, 1, 1, 1, 0};
    std::vector<int> order{0,1,2,3,4};
    std::sort(order.begin(),order.end(),[&](int a,int b){return z[a]!=z[b]?z[a]>z[b]:a<b;});
    double den=0;for(float v:z)den+=std::exp(v);
    double mass=0;std::vector<int> nucleus;
    for(int id:order){nucleus.push_back(id);mass+=std::exp(z[id])/den;if(mass>=0.7)break;}
    assert((nucleus==std::vector<int>{0,1,2}));
    uint32_t lo=float_to_ordered_u32(-std::numeric_limits<float>::infinity());
    uint32_t hi=float_to_ordered_u32(std::numeric_limits<float>::infinity());
    for(int iter=0;iter<32;++iter){uint32_t mid=uint32_t((uint64_t(lo)+hi+1)/2);float tau=ordered_u32_to_float(mid);double m=0;for(float v:z)if(v>=tau)m+=std::exp(v)/den;if(m>=0.7)lo=mid;else hi=mid-1;}
    float tau=ordered_u32_to_float(lo);assert(tau==1.f);
    int left=0,right=4;while(left<right){int mid=(left+right)/2;double m=0;for(int id=0;id<5;++id)if(z[id]>tau||(z[id]==tau&&id<=mid))m+=std::exp(z[id])/den;if(m>=0.7)right=mid;else left=mid+1;}assert(left==2);
    std::array<double,5> p{};for(int id=0;id<5;++id)p[id]=std::exp(z[id])/den;
    std::array<int,5> counts{};constexpr int n=200000;
    for(int step=0;step<n;++step){
        double u=rng_u01(42,step,0);assert(u>0&&u<1);
        int result=-1;
        if(u<p[0])result=0;
        else if(u<p[0]+p[1])result=1;
        else {
            double best=-std::numeric_limits<double>::infinity();
            for(int id=0;id<5;++id)if(id!=0&&id!=1){double v=rng_u01(42,step,id+1);double score=z[id]-std::log(-std::log(v));if(score>best){best=score;result=id;}}
        }
        assert(result>=0);++counts[result];
    }
    double tv=0;for(int i=0;i<5;++i)tv+=std::abs(double(counts[i])/n-p[i]);tv*=0.5;
    assert(tv<0.01);std::printf("sampling math: TV %.6f\n",tv);
}
