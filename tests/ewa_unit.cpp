#include "../src/agents/ewa.hpp"
#include <iostream>
#include <cassert>
#include <iomanip>
using namespace ewa;
void preprint_two_rounds(){
    // Price P=20 translates the configurable coefficients into [8,10,12].
    // Exercise the exact Seller::update and softmax used by every replay.
    for(double delta:{0.,.5}){
        Params cfg;
        cfg.choices={.4,.5,.6}; cfg.rho=.9; cfg.phi=.8; cfg.initial=cfg.lambda=.5;
        cfg.a0=10;cfg.n0=0;cfg.delta=delta;cfg.check();
        Seller s;s.init(cfg);
        const Vec prices={8,10,12};
        for(int k=0;k<3;k++)assert(cfg.choices[k]*20==prices[k]);
        const Vec payoff[]={{5,5,0},{3,0,0}};
        const Vec expected[]={{delta*5,5,0},{delta==0?0.:3.5/1.9,4./1.9,0}};
        const Vec rounded[]={{delta*5,5,0},{delta==0?0.:1.8421053,2.1052632,0}};
        assert(s.n==0 && s.a==Vec({10,10,10}));
        const int chosen=1;
        for(int t=0;t<2;++t){
            s.update(chosen,payoff[t][chosen],payoff[t]);
            assert(std::abs(s.n-(t?1.9:1.))<1e-13);
            const auto p=softmax(s.a,.5);
            double sum=0;
            for(double x:expected[t])sum+=std::exp(.5*x);
            for(int k=0;k<3;++k){
                assert(std::abs(s.a[k]-expected[t][k])<1e-12);
                assert(std::abs(s.a[k]-rounded[t][k])<5e-8);
                assert(std::abs(p[k]-std::exp(.5*expected[t][k])/sum)<1e-12);
            }
            std::cout<<std::setprecision(10)<<"delta="<<delta<<" round="<<t+1<<" N="<<s.n
                     <<" A=["<<s.a[0]<<","<<s.a[1]<<","<<s.a[2]<<"] P=["
                     <<p[0]<<","<<p[1]<<","<<p[2]<<"] passed\n";
        }
        assert(s.cumulative==5);
    }
}
int main(){
    preprint_two_rounds();
    Params p; p.choices={.1,.5,1};p.check();
    Seller real;real.init(p);
    auto start=softmax(real.a,1);
    assert(start[0]==1./3 && start[1]==start[2] && real.n==0);
    real.update(1,12,{});
    assert(real.n==1 && real.a==Vec({0,12,0}));
    real.update(2,-4,{});
    assert(std::abs(real.a[1]-9.6/1.9)<1e-12 && real.a[2]==-4/1.9 && real.cumulative==8);
    auto stable=softmax({1e6,1e6-1,-1e6},1);
    assert(std::abs(stable[0]-1/(1+std::exp(-1)))<1e-13 && stable[2]==0);
    std::array<double,4> q={100,40,80,INF};
    auto alt=hypothetical(p.choices,0,2,100,4,q,102);
    assert(alt==Vec({36,0,0}) && q[0]==100 && auction(q,100,false,102).winner==1);
    p.delta=.3;Seller cf;cf.init(p);cf.update(2,0,alt);
    assert(std::abs(cf.a[0]-10.8)<1e-12 && cf.a[2]==0 && real.n==1.9);
    assert(hypothetical(p.choices,0,2,100,4,{100,INF,INF,INF},102)==Vec({96,96,0}));
    std::cout<<"EWA hand cases and stable softmax passed\n";
}
