// LEMON 1.3.1 CostScaling (default PARTIAL_AUGMENT, factor 16) on the same exact integer network as
// lemon_int_bridge.cpp (NetworkSimplex); only the algorithm class differs.
#include <lemon/list_graph.h>
#include <lemon/cost_scaling.h>
#include <boost/multiprecision/cpp_int.hpp>
#include <fstream>
#include <vector>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <chrono>
using boost::multiprecision::cpp_int;
using Flow=__int128_t;
const cpp_int S("1000000000000000000000000000000");
const long double SF=1e30L; const long long CS=1000000000000LL;
// Exact floor of the stored binary64 value times the decimal scale.
Flow scaled(double x){int exp;double v=std::frexp(x,&exp);uint64_t mant=std::ldexp(v,53);cpp_int q=S*mant;exp-=53;if(exp>=0)q<<=exp;else q>>=-exp;return q.convert_to<Flow>();}
int main(int argc,char**argv){try{
 if(argc!=2)throw std::runtime_error("one run directory required");
 std::string dir=argv[1];std::ifstream f(dir+"/network.bin",std::ios::binary);int64_t m,n;f.read((char*)&m,8);f.read((char*)&n,8);
 if(!f || m<=0 || n<=0)throw std::runtime_error("bad network header");
 std::vector<double>a(m),b(n);f.read((char*)a.data(),m*8);f.read((char*)b.data(),n*8);
 // all input arrays are read into memory first; the timer then covers the integer
 // scaling and rounding of supplies, capacities and costs, graph and map construction, and run(). File I/O excluded.
 std::vector<double>cu((size_t)m*n*2);f.read((char*)cu.data(),(std::streamsize)((size_t)m*n*16));if(!f)throw std::runtime_error("short arc data");
 auto t0=std::chrono::steady_clock::now();
 std::vector<Flow> aa(m),bb(n);Flow sa=0,sb=0,total=S.convert_to<Flow>();
 for(int i=0;i<m;i++){aa[i]=scaled(a[i]);sa+=aa[i];}for(int j=0;j<n;j++){bb[j]=scaled(b[j]);sb+=bb[j];}
 int ia=std::max_element(a.begin(),a.end())-a.begin(),ib=std::max_element(b.begin(),b.end())-b.begin();
 aa[ia]+=total-sa;bb[ib]+=total-sb;sa=sb=0;long double err=0;
 for(int i=0;i<m;i++){sa+=aa[i];err=std::max(err,std::abs((long double)aa[i]/SF-a[i])/a[i]);if(aa[i]<=0)throw std::runtime_error("nonpositive rounded supply");}
 for(int j=0;j<n;j++){sb+=bb[j];err=std::max(err,std::abs((long double)bb[j]/SF-b[j])/b[j]);if(bb[j]<=0)throw std::runtime_error("nonpositive rounded demand");}
 if(sa!=total || sb!=total || err>=1e-12L)throw std::runtime_error("exact balance / marginal relative rounding gate failed");
 lemon::ListDigraph g;std::vector<lemon::ListDigraph::Node>nodes;for(int i=0;i<m+n;i++)nodes.push_back(g.addNode());
 lemon::ListDigraph::NodeMap<Flow>supply(g);for(int i=0;i<m;i++)supply[nodes[i]]=aa[i];for(int j=0;j<n;j++)supply[nodes[m+j]]=-bb[j];
 lemon::ListDigraph::ArcMap<long long>cost(g);lemon::ListDigraph::ArcMap<Flow>upper(g);std::vector<lemon::ListDigraph::Arc>arcs;arcs.reserve(m*n);
 long double uerr=0;double c,u;
 for(int i=0;i<m;i++)for(int j=0;j<n;j++){
  c=cu[2*((size_t)i*n+j)];u=cu[2*((size_t)i*n+j)+1];if(!std::isfinite(c) || !std::isfinite(u) || u<=0 || std::abs(c)>100)throw std::runtime_error("invalid arc data");
  auto arc=g.addArc(nodes[i],nodes[m+j]);arcs.push_back(arc);cost[arc]=std::llround(c*CS);upper[arc]=scaled(u);
  uerr=std::max(uerr,std::abs((long double)upper[arc]/SF-u)/u);
  // Integer product-plan witness: aa_i*bb_j/total <= floored U_ij.
  if(cpp_int(aa[i])*cpp_int(bb[j])>cpp_int(upper[arc])*S)throw std::runtime_error("rounded product witness violates capacity");
 }
 if(uerr>=1e-12L)throw std::runtime_error("capacity relative rounding gate failed");
 std::vector<double>().swap(cu);
 using NS=lemon::CostScaling<lemon::ListDigraph,Flow,long long>;NS ns(g);ns.costMap(cost).upperMap(upper).supplyMap(supply);auto status=ns.run();double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();{std::ofstream mt(dir+"/metrics.txt");mt<<std::setprecision(17)<<(status==NS::OPTIMAL?"OPTIMAL":"NOT_OPTIMAL")<<" "<<sec<<std::endl;}
 std::cout<<"LEMON status "<<status<<" (OPTIMAL="<<NS::OPTIMAL<<")"<<std::endl;if(status!=NS::OPTIMAL)return 2;
 std::ofstream out(dir+"/lemon_solution.bin",std::ios::binary);
 for(auto arc:arcs){double x=(long double)ns.flow(arc)/SF;out.write((char*)&x,8);}for(auto node:nodes){double p=(long double)ns.potential(node)/CS;out.write((char*)&p,8);}
 std::ofstream audit(dir+"/integer_audit.json");audit<<std::setprecision(20)<<"{\"flow_scale\":\"1e30\",\"cost_scale\":\"1e12\",\"flow_type\":\"signed int128\",\"cost_type\":\"int64\",\"exact_integer_totals_equal\":true,\"product_witness_checked\":true,\"max_relative_marginal_rounding\":"<<(double)err<<",\"max_relative_capacity_rounding\":"<<(double)uerr<<",\"cost_rounding_absolute_bound\":5e-13}";
 }catch(std::bad_alloc&e){std::cerr<<e.what()<<std::endl;return 4;}catch(std::exception&e){std::cerr<<e.what()<<std::endl;return 3;}return 0;
}
