#pragma once
#include "../auction/reverse.hpp"
#include <vector>
#include <numeric>
#include <string>
#include <stdexcept>
#include <fstream>
#include <map>

// A seller receives only its own expected cost and the public market price.
// Samples use a separate deterministic stream from the auction tie-break.
namespace ewa {
using Vec=std::vector<double>;
struct Params {
    double rho=.9,phi=.8,delta=0,a0=10,n0=0,initial=.01,lambda=.01,switch_s=0;
    Vec choices;
    double intensity(double t) const {return t<switch_s?initial:lambda;}
    void check()const{
        if(choices.empty() || !(0<=rho&&rho<=1 && 0<=phi&&phi<=1 && 0<=delta&&delta<=1 &&
           n0>=0 && initial>=0 && lambda>=0 && std::isfinite(lambda+initial+a0+n0)))
            throw std::invalid_argument("EWA parameters");
        double last=0;
        for(double x:choices){
            if(!(x>last&&x<=1))throw std::invalid_argument("EWA price grid");
            last=x;
        }
    }
};
inline Vec softmax(const Vec &a,double lambda){
    const double m=*std::max_element(a.begin(),a.end());
    Vec p(a.size());double sum=0;
    for(size_t k=0;k<a.size();k++)sum+=(p[k]=std::exp(lambda*(a[k]-m)));
    for(auto &x:p)x/=sum;
    return p;
}
inline double draw(uint64_t key,int dc){
    uint64_t z=key+0x632be59bd9b4e019ULL*(dc+1);
    z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
    z=(z^(z>>27))*0x94d049bb133111ebULL;
    return double((z^(z>>31))>>11)*0x1p-53;
}
struct Decision {
    int id,round,dc,k;
    int seq,seen;
    double t,price,prediction,u,prob,peak;
    double bid=0,payment=0;
    int winner=-1;
    Vec hypothetical;
};
struct Seller {
    Params cfg;
    int decisions=0,updates=0;
    double n=0,cumulative=0;
    Vec a;
    void init(const Params &p){
        cfg=p; n=cfg.n0; a.assign(cfg.choices.size(),cfg.a0);
    }
    Decision choose(int id,int round,int dc,double t,double price,double predicted,uint64_t key){
        auto p=softmax(a,cfg.intensity(t));
        double u=draw(key,dc);
        int k=0;
        double c=p[0];
        while(c<=u && k+1<int(p.size())) c+=p[++k];
        return {id,round,dc,k,++decisions,updates,t,price,predicted,u,p[k],
                *std::max_element(p.begin(),p.end()),price*cfg.choices[k],0,-1,{}};
    }
    // Feedback is sequenced by observation time, never by submission index.
    void update(int chosen,double profit,const Vec& alt){
        const double old=n;
        n=cfg.rho*old+1;
        for(size_t k=0;k<a.size();++k){
            double reward=int(k)==chosen?profit:(cfg.delta?cfg.delta*alt.at(k):0.);
            a[k]=(cfg.phi*old*a[k]+reward)/n;
        }
        cumulative+=profit;
        ++updates;
    }
};
inline Vec hypothetical(const Vec& choices,int dc,int selected,double price,double predicted,
                        const std::array<double,4>& submitted,uint64_t key){
    Vec result(choices.size(),0);
    for(size_t k=0;k<choices.size();k++){
        if(int(k)==selected)continue;
        auto trial=submitted;
        trial[dc]=price*choices[k];
        auto alt=auction(trial,price,false,key);
        if(alt.winner==dc)result[k]=alt.payment-predicted;
    }
    return result;
}

// Mechanism-side adapter. No unchosen payoffs or competing bids enter a
// realized seller. Held records are invisible to choose().
struct Adapter {
    Params cfg;
    std::string roles;
    Seller sellers[4];
    Decision current[4];
    std::map<int,Decision> pending;
    std::ofstream output;
    Vec row;
    double pilot_stop=0;
    Adapter(const std::string& spec,const std::string& path){
        std::ifstream f(spec);int size;
        if(!(f>>roles>>cfg.rho>>cfg.phi>>cfg.delta>>cfg.a0>>cfg.n0>>cfg.initial>>cfg.lambda
             >>cfg.switch_s>>pilot_stop>>size) || size<1 || roles.size()!=4 ||
             roles.find_first_not_of("01E")!=std::string::npos)throw std::invalid_argument("bad EWA run spec");
        cfg.choices.resize(size);
        for(auto &x:cfg.choices)if(!(f>>x))throw std::invalid_argument("missing coefficient");
        cfg.check();
        for(auto& s:sellers)s.init(cfg);
        output.exceptions(std::ios::failbit|std::ios::badbit);
        output.open(path,std::ios::binary);
    }
    double quote(int dc,int id,int round,double t,double price,double predicted,uint64_t key){
        if(roles[dc]!='E')return bid(price,predicted,roles[dc]=='1',false);
        if(price-predicted<=0)return INF;
        current[dc]=sellers[dc].choose(id,round,dc,t,price,predicted,key);
        return current[dc].bid;
    }
    void apply(const Decision& d,double t,double profit){
        auto &s=sellers[d.dc];
        s.update(d.k,profit,d.hypothetical);
        auto p=softmax(s.a,cfg.intensity(t));
        row={double(d.id),double(d.round),double(d.dc),double(d.seq),double(d.seen),
             double(s.updates),d.t,t,double(d.k),cfg.choices[d.k],d.price,d.bid,d.prediction,
             double(d.winner),d.payment,profit,s.cumulative,s.n,d.u,d.prob,d.peak,
             cfg.intensity(d.t),cfg.intensity(t)};
        row.insert(row.end(),s.a.begin(),s.a.end());
        row.insert(row.end(),p.begin(),p.end());
        row.insert(row.end(),d.hypothetical.begin(),d.hypothetical.end());
        output.write(reinterpret_cast<const char*>(row.data()),row.size()*sizeof(double));
    }
    void close_round(const std::array<double,4>& quotes,const Sale& sale,uint64_t key){
        for(int dc=0;dc<4;dc++)if(roles[dc]=='E' && std::isfinite(quotes[dc])){
            Decision &d=current[dc];
            d.winner=sale.winner;d.payment=sale.payment;
            if(cfg.delta>0)d.hypothetical=hypothetical(cfg.choices,dc,d.k,d.price,d.prediction,quotes,key);
            if(sale.winner==dc){
                if(!pending.emplace(d.id,std::move(d)).second)throw std::logic_error("duplicate award");
            }else apply(d,d.t,0);
        }
    }
    void resolve(int id,double t,double fine){
        auto it=pending.find(id);
        if(it==pending.end())return;
        apply(it->second,t,it->second.payment-fine);
        pending.erase(it);
    }
    void finish(double t,const std::vector<Order>& orders){
        if(!pilot_stop){
            while(!pending.empty()){
                int id=pending.begin()->first;
                resolve(id,t,orders[id].fine_dead);
            }
            for(const auto& s:sellers)if(s.updates!=s.decisions)throw std::logic_error("missing feedback");
        }
        output.close();
    }
};
}
