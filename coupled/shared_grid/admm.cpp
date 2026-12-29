// Simultaneous four-agent updates, t,e blocks independent. See p2p.consensus.
#include <algorithm>
#include <cmath>
#include <vector>
struct Block { double mu[4]{},z[4]{},v1,v2,lo1,lo2,hi1,hi2,ask1,ask2; };
extern "C" int batch(int t, int limit, double rho,double reg,double fee,double tol,double qty,
 const double* val,const double* buy,const double* sell,const double* ask,double* w,double* p,double* hist){
 const int u[]={0,0,0,1,1,2},v[]={1,2,3,2,3,3};
 double h=1/(rho*6),denom=1/(reg+h);
 std::vector<Block> blocks(t*6);
 for(int i=0;i<t*6;i++){
  int j=i/6*4+u[i%6],k=i/6*4+v[i%6];
  auto &b=blocks[i]; b.v1=val[j];b.v2=val[k];b.ask1=ask[j];b.ask2=ask[k];b.lo1=-sell[j];b.lo2=-sell[k];b.hi1=buy[j];b.hi2=buy[k];
 }
 std::vector<double> ds(t*4);
 for(int it=0;it<limit;it++){
  std::fill(ds.begin(),ds.end(),0);
  double pr=0,du=0,cons=0;
  for(int i=0;i<t*6;i++){
   auto &b=blocks[i];
   int j=u[i%6],k=v[i%6];
   double sum=b.mu[0]+b.mu[1]+b.mu[2]+b.mu[3],m[4];
   for(int z=0;z<4;z++)m[z]=(2*b.mu[z]+sum-b.z[z]/rho)/6;
   auto prox=[&](double s,double l,double r,double ask){
     return std::clamp((std::max(0.,s-fee)+std::min(0.,s+ask))*denom,l,r);
   };
   double a=prox(b.v1-m[j],b.lo1,b.hi1,b.ask1),c=prox(b.v2-m[k],b.lo2,b.hi2,b.ask2);
   m[j]+=a*h;m[k]+=c*h;
   double next=m[0]+m[1]+m[2]+m[3];
   for(int z=0;z<4;z++){
     double d=m[z]-b.mu[z]; ds[4*(i/6)+z]+=d*d;
     b.mu[z]=m[z]; b.z[z]+=rho*(4*m[z]-next);
   }
   pr=std::max(pr,std::abs(a+c));
   cons=std::max(cons,*std::max_element(m,m+4)-*std::min_element(m,m+4));
   w[i]=(a-c)*.5;p[i]=next*.25;
  }
  du=std::sqrt(*std::max_element(ds.begin(),ds.end()));
  hist[4*it]=it+1; hist[4*it+1]=pr;hist[4*it+2]=du;hist[4*it+3]=cons;
  if(pr<=qty && du<=tol && cons<=tol)return it+1;
 }
 return limit;
}
