// Independent native SAT C-API and incremental local-search fixture.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>
extern "C" {
using P=void*;
P Z3_mk_config(); void Z3_del_config(P); P Z3_mk_context(P); void Z3_del_context(P);
P Z3_mk_bool_sort(P); P Z3_mk_string_symbol(P,const char*); P Z3_mk_const(P,P,P); P Z3_mk_not(P,P); P Z3_mk_or(P,unsigned,P const*);
P Z3_mk_tactic(P,const char*); void Z3_tactic_inc_ref(P,P); void Z3_tactic_dec_ref(P,P);
P Z3_mk_solver_for_logic(P,P); P Z3_mk_true(P); P Z3_mk_false(P); void Z3_solver_set_initial_value(P,P,P,P);
P Z3_mk_solver_from_tactic(P,P); P Z3_mk_solver(P); P Z3_mk_simple_solver(P);
void Z3_solver_inc_ref(P,P); void Z3_solver_dec_ref(P,P); void Z3_solver_reset(P,P); void Z3_solver_assert(P,P,P); int Z3_solver_check(P,P);
P Z3_solver_get_model(P,P); void Z3_model_inc_ref(P,P); void Z3_model_dec_ref(P,P); bool Z3_model_eval(P,P,P,bool,P*); int Z3_get_bool_value(P,P);
const char* Z3_get_full_version();
}
struct Native {
 P ctx,solver,tactic=nullptr; int mode; std::vector<P> pos,neg;
 Native(int mode):mode(mode){P cfg=Z3_mk_config();ctx=Z3_mk_context(cfg);Z3_del_config(cfg);create();}
 void create(){if(mode==0){tactic=Z3_mk_tactic(ctx,"sat");Z3_tactic_inc_ref(ctx,tactic);solver=Z3_mk_solver_from_tactic(ctx,tactic);Z3_tactic_dec_ref(ctx,tactic);tactic=nullptr;}else if(mode==1)solver=Z3_mk_solver(ctx);else if(mode==2)solver=Z3_mk_simple_solver(ctx);else solver=Z3_mk_solver_for_logic(ctx,Z3_mk_string_symbol(ctx,"QF_FD"));Z3_solver_inc_ref(ctx,solver);}
 ~Native(){Z3_solver_dec_ref(ctx,solver);Z3_del_context(ctx);}
 int solve(int n,int m,const int* c,int8_t* answer,bool reset,const int8_t* hint=nullptr){
  if(reset)Z3_solver_reset(ctx,solver);else{Z3_solver_dec_ref(ctx,solver);create();}
  while((int)pos.size()<n){std::string s="x"+std::to_string(pos.size());P a=Z3_mk_const(ctx,Z3_mk_string_symbol(ctx,s.c_str()),Z3_mk_bool_sort(ctx));pos.push_back(a);neg.push_back(Z3_mk_not(ctx,a));}
  for(int i=0;i<m;++i){P lits[3];for(int j=0;j<3;++j){int q=c[3*i+j];lits[j]=q>0?pos[q-1]:neg[-q-1];}Z3_solver_assert(ctx,solver,Z3_mk_or(ctx,3,lits));}
  if(hint)for(int i=0;i<n;++i)Z3_solver_set_initial_value(ctx,solver,pos[i],hint[i]?Z3_mk_true(ctx):Z3_mk_false(ctx));
  int result=Z3_solver_check(ctx,solver);if(result==1){P model=Z3_solver_get_model(ctx,solver);Z3_model_inc_ref(ctx,model);for(int i=0;i<n;++i){P v=nullptr;if(!Z3_model_eval(ctx,model,pos[i],true,&v)){Z3_model_dec_ref(ctx,model);return 0;}int b=Z3_get_bool_value(ctx,v);if(!b){Z3_model_dec_ref(ctx,model);return 0;}answer[i]=(b==1);}Z3_model_dec_ref(ctx,model);}return result;
 }
};
struct Search {
 int n,m;std::vector<int> literals, count, unsat, where;std::vector<std::vector<int>> occurrence;std::vector<int8_t> a,best_a;std::mt19937_64 rng;int best,used=0,last_best=0,stall=0;double noise;
 Search(int n,int m,const int*c,uint64_t seed,double noise):n(n),m(m),literals(c,c+3*m),count(m),where(m,-1),occurrence(n),a(n),best_a(n),rng(seed),noise(noise){
  for(int i=0;i<n;++i)a[i]=rng()&1;
  for(int j=0;j<m;++j){for(int k=0;k<3;++k){int l=literals[j*3+k];occurrence[std::abs(l)-1].push_back(j*3+k);count[j]+=(a[std::abs(l)-1]==(l>0));}if(!count[j])add(j);}best=unsat.size();best_a=a;last_best=best;}
 void add(int j){where[j]=unsat.size();unsat.push_back(j);}
 void remove(int j){int i=where[j],k=unsat.back();unsat[i]=k;where[k]=i;unsat.pop_back();where[j]=-1;}
 int delta(int x){int d=0;for(int s:occurrence[x]){int j=s/3;bool lit=a[x]==(literals[s]>0);d+=lit?(count[j]==1):-(count[j]==0);}return d;}
 void flip(int x){for(int s:occurrence[x]){int j=s/3;int old=count[j];count[j]+=(a[x]==(literals[s]>0))?-1:1;if(old==0)remove(j);if(count[j]==0)add(j);}a[x]^=1;}
 void advance(int k){last_best=best;for(int z=0;z<k && best;++z){int cl=unsat[rng()%unsat.size()];int x=0;if(std::generate_canonical<double,53>(rng)<noise)x=std::abs(literals[3*cl+rng()%3])-1;else{int dmin=100000,t=0,ids[3];for(int j=0;j<3;++j){int i=std::abs(literals[3*cl+j])-1,d=delta(i);if(d<dmin){dmin=d;t=0;}if(d==dmin)ids[t++]=i;}x=ids[rng()%t];}flip(x);++used;if((int)unsat.size()<best){best=unsat.size();best_a=a;}}
  stall=best<last_best?0:stall+1;
 }
 bool check(){int b=0;for(int j=0;j<m;++j){int k=0,bb=0;for(int l=0;l<3;++l){int x=literals[3*j+l];k+=(a[std::abs(x)-1]==(x>0));bb+=(best_a[std::abs(x)-1]==(x>0));}if(k!=count[j] || (k==0)!=(where[j]>=0))return false;if(where[j]>=0&&unsat[where[j]]!=j)return false;b+=bb==0;}return b==best;}
};
extern "C" {
P native_new(int mode){return new Native(mode);} void native_free(P x){delete (Native*)x;}
int native_solve(P x,int n,int m,const int*c,int8_t*a,int reset){return ((Native*)x)->solve(n,m,c,a,reset!=0);}
int native_solve_hint(P x,int n,int m,const int*c,int8_t*a,int reset,const int8_t* hint){return ((Native*)x)->solve(n,m,c,a,reset!=0,hint);}
const char* native_version(){return Z3_get_full_version();}
P search_new(int n,int m,const int*c,uint64_t seed,double noise){return new Search(n,m,c,seed,noise);}
void search_free(P p){delete (Search*)p;}
void search_advance(P p,int k,int* stats){auto*s=(Search*)p;s->advance(k);stats[0]=s->used;stats[1]=s->best;stats[2]=s->unsat.size();stats[3]=s->last_best-s->best;stats[4]=s->stall;}
int search_check(P p){return ((Search*)p)->check();}void search_answer(P p,int8_t* a){auto*s=(Search*)p;std::memcpy(a,s->best_a.data(),s->n);}
}
