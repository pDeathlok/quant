// Up to two distinct products, one lot each. All signals precede this open.
// Families 0..3 reproduce original one-lot policies. 4 independent, 5 risk capped,
// 6 core+minimum-variance hedge, 7 relative carry+relative momentum.
#include <algorithm>
#include <cmath>

static int portfolio_impl(const double* x,const double* f,const double* e,
 const double* cov,const int* calendar,const int* schedule,int days,int start,int count,
 int bps,int evidence_count,int margin_mode,double capital,double fee,double margin,double second_budget_cap,
 double* out,double* trace,const double* vol,int overlay,double* events,
 const double* tail,int role,double* actions,int intervention=-1,bool intervention_cold=false,bool open_funding=false){
    const int P=4,F=17,W=34;
    int side[P]={},code[P]={-1,-1,-1,-1},opened[P]={},streak[P]={},limit[P]={};
    double mark[P]={};
    double episode_pnl[P]={};
    bool cooling[P]={};int recovered[P]={};
    int aux=-1,aux_kind=0;
    double equity=capital,peak=capital,dd=0,fees=0;
    int trades=0,active=0,forced_count=0,breaches=0,demand=0,blocked=0,core=-1;
    bool force_flat=false;
    if(capital<=0 || start<0 || start+count>days)return 1;
    auto row=[&](int d,int p){return x+(d*P+p)*F;};
    auto sumlots=[&](const int* s){int n=0;for(int p=0;p<P;++p)n+=std::abs(s[p]);return n;};
    for(int k=0;k<count;++k){
        int d=start+k,family=schedule[d],old_family=k?schedule[d-1]:family;
        // 8..10 are risk-budget portfolios with aux55/confidence60/opposing
        // policies. Keep original family ids and behavior unchanged.
        int mode=family>=8?5:family;
        int policy=family>=8?family-7:family<4?family:0;
        int wanted[P]={},reason[P]={},raw=0,funded=0,entry_count=0;
        double leg_fee[P]={},leg_pnl[P]={};
        bool any_exit=false,changed=family!=old_family;
        int existing=sumlots(side);
        // vol: [day, product, held/candidate, 8] at the PREVIOUS close.
        // valid, long-retrace, short-retrace, GK/sigma, location, close,
        // absolute overnight gap/sigma, lagged EWMA daily sigma.
        auto vr=[&](int p,int candidate){return vol+((d*P+p)*2+candidate)*8;};
        if(overlay==3 || intervention_cold)for(int p=0;p<P;++p)if(cooling[p]){
            const double* v=vr(p,1);
            bool calm=v[0] && v[3]<1. && v[6]<1.;
            recovered[p]=calm?recovered[p]+1:0;
            if(recovered[p]>=2){cooling[p]=false;recovered[p]=0;}
        }
        auto position_margin=[&](const int* s,bool settled,bool stressed){
            double longs=0,shorts=0;
            for(int p=0;p<P;++p)if(s[p]){
                const double* r=row(d,p);
                double price=settled?r[3]:r[1];
                if(stressed)price*=1-s[p]*std::max(.05,3*r[5]);
                (s[p]>0?longs:shorts)+=price*r[4]*margin;
            }
            return margin_mode?std::max(longs,shorts):longs+shorts;
        };
        auto reserve=[&](const int* s,double cash){
            if(open_funding)return true;
            double loss=0;
            for(int p=0;p<P;++p)if(s[p]){const double* r=row(d,p);loss+=r[1]*r[4]*std::max(.05,3*r[5]);}
            return cash-loss-position_margin(s,false,true)>=.20*cash;
        };
        auto cost=[&](const int* s){
            double total=0;
            for(int p=0;p<P;++p){const double* r=row(d,p);
                if(side[p] && s[p]==side[p] && code[p]==(int)r[13])continue;
                if(side[p])total+=mark[p]*fee;
                if(s[p])total+=r[1]*r[4]*fee;
            }
            return total;
        };
        auto affordable=[&](const int* s){
            if(open_funding)return true;
            double c=cost(s);
            return equity>=position_margin(s,false,false)+c && reserve(s,equity-c);
        };
        auto variance=[&](const int* s)->double{
            double v=0;
            for(int a=0;a<P;++a)if(s[a])for(int b=0;b<P;++b)if(s[b]){
                double c=cov[(d*P+a)*P+b];
                if(!std::isfinite(c))return INFINITY;
                v+=s[a]*s[b]*row(d,a)[1]*row(d,a)[4]*row(d,b)[1]*row(d,b)[4]*c;
            }
            return std::max(0.,v);
        };
        auto carry=[&](const int* s){
            double value=0;
            for(int p=0;p<P;++p)if(s[p])value-=s[p]*row(d,p)[15]*row(d,p)[1]*row(d,p)[4];
            return value;
        };
        // role 1 cash defense, 2 alpha, 3 hedge, 4 conditional allocation.
        // Existing entry/continuation predictions stay frozen. Tail scenarios
        // and nominal values are known at the signal close, never next returns.
        auto evidence=[&](int p,int s){return e+((((((d*P+p)*2+(s>0?1:0))*2+bps)*2+(policy==3))*evidence_count+3)*3);};
        auto known_notional=[&](int p){return vr(p,1)[5]*row(d,p)[4];};
        auto add_mu=[&](int p,int s){return (evidence(p,s)[1]+2*((bps?.0006:.0003)-fee))*known_notional(p);};
        auto tail_row=[&](int c,int cs,int p,int s){return tail+(((((d*P+c)*2+(cs>0))*P+p)*2+(s>0))*3);};
        double core_mu=NAN,core_es=NAN,hold_utility=NAN;
        bool defense=false;
        if(role && core>=0 && side[core]){
            const double* state=f+((((opened[core]*21+d-opened[core])*P+core)*2+bps)*5);
            if(std::isfinite(state[0]) && std::isfinite(state[3]))core_mu=state[0]*state[3];
            const double* v=vr(core,0);
            int votes=0;
            if(v[0]){votes+=(side[core]>0?v[1]:v[2])>1.5;votes+=v[3]>1.5;
                votes+=side[core]>0?v[4]<1./3.:v[4]>2./3.;}
            defense=(std::isfinite(state[0]) && state[0]<=0) || votes>=2;
            core_es=tail_row(core,side[core],core,side[core])[0];
            hold_utility=core_mu-.5*core_es;
        }
        double* action=actions?actions+k*16:nullptr;
        if(action){action[0]=core;action[1]=aux;action[2]=aux_kind;action[3]=defense;
            action[5]=core_mu;action[6]=core_es;}
        double prior_long=0,prior_short=0;
        for(int p=0;p<P;++p)if(side[p])(side[p]>0?prior_long:prior_short)+=mark[p]*margin;
        bool forced=!open_funding && (force_flat || (existing && equity<(margin_mode?std::max(prior_long,prior_short):prior_long+prior_short)));
        bool pair_exit=false;
        for(int p=0;p<P;++p)if(side[p]){
            const double* r=row(d,p);
            bool close=changed || forced;
            int why=changed?5:forced?6:0;
            if(overlay && !close){
                const double* v=vr(p,0);
                if(v[0]){
                    int votes=(side[p]>0?v[1]:v[2])>1.5;
                    votes+=v[3]>1.5;
                    votes+=side[p]>0?v[4]<1./3.:v[4]>2./3.;
                    // Remove today's overnight mark from accumulated PnL.
                    // Profit status uses yesterday CLOSE, including paid fees
                    // and a hypothetical exit fee; future open cancels out.
                    double signal_pnl=episode_pnl[p]+side[p]*(v[5]*r[4]-mark[p])-v[5]*r[4]*fee;
                    if(votes>=2 && (overlay!=1 || signal_pnl>1e-8)){
                        close=true;why=7;
                        if(overlay==3){cooling[p]=true;recovered[p]=0;}
                        if(events){double* ev=events+k*P*6+p*6;
                            ev[0]=1;ev[1]=signal_pnl;ev[2]=votes;}
                    }
                }
            }
            if(!close && role && p!=core){
                close=d-opened[p]>=5;
                if(!close && aux_kind==1){
                    const double* pred=evidence(p,side[p]);
                    close=!std::isfinite(pred[0]) || pred[0]<.55 || !std::isfinite(add_mu(p,side[p])) || add_mu(p,side[p])<=0;
                }
                if(!close && aux_kind==2){
                    const double* tr=tail_row(core,side[core],p,side[p]);
                    close=!defense || !std::isfinite(tr[1]) || tr[1]>=tr[0];
                }
                if(close)why=9;
            }else if(!close && mode==7){
                close=d-opened[p]>=20 || carry(side)<=0;
                if(close)why=3;
            }else if(!close && !(mode==6 && p!=core)){
                close=d-opened[p]>=20 || (policy==3 && (side[p]>0?r[10]:r[9])>=.35)
                    || d-opened[p]>=limit[p];
                if(close)why=3;
                if(!close){
                    const double* state=f+((((opened[p]*21+d-opened[p])*P+p)*2+bps)*5);
                    if(state[4]!=side[p])return 3;
                    streak[p]=(std::isfinite(state[0]) && state[0]<=0)?streak[p]+1:0;
                    close=streak[p]>=2;
                    if(close)why=2;
                }
            }
            if(!close && d==intervention){
                close=true;why=11;
                if(intervention_cold){cooling[p]=true;recovered[p]=0;}
            }
            if(close){any_exit=true;reason[p]=why;if(mode>=6)pair_exit=true;}
            else wanted[p]=side[p];
        }
        if(role && core>=0 && !wanted[core]){
            for(int p=0;p<P;++p)if(wanted[p]){wanted[p]=0;reason[p]=10;any_exit=true;}
        }
        if(pair_exit)for(int p=0;p<P;++p)if(wanted[p]){wanted[p]=0;reason[p]=2;}
        if(sumlots(wanted) && !reserve(wanted,equity)){
            // Remove auxiliary risk first; a hedge never forces continued core
            // exposure merely to avoid realizing the auxiliary loss.
            if(role && aux>=0 && wanted[aux]){wanted[aux]=0;reason[aux]=4;any_exit=true;}
        }
        if(sumlots(wanted) && !reserve(wanted,equity)){
            for(int p=0;p<P;++p)if(wanted[p]){wanted[p]=0;reason[p]=4;}
            any_exit=true;
        }
        bool due=calendar[d] && !forced && !any_exit && (!changed || !existing)
            && (mode<4?existing==0:mode>=6?existing==0:sumlots(wanted)<2);
        if(due && mode==7){
            double best=-INFINITY;
            int selected_a=-1,selected_b=-1;
            for(int a=0;a<P;++a)for(int b=0;b<P;++b)if(a!=b){
                const double* ra=row(d,a);const double* rb=row(d,b);
                if(!ra[0] || !rb[0] || !std::isfinite(ra[15]) || !std::isfinite(rb[15])
                   || !std::isfinite(ra[16]) || !std::isfinite(rb[16]) || ra[16]<rb[16])continue;
                int trial[P]={};trial[a]=1;trial[b]=-1;
                double expected=carry(trial)*20/244.-2*fee*(ra[1]*ra[4]+rb[1]*rb[4]);
                if(expected<=0)continue;
                int aa[P]={},bb[P]={};aa[a]=1;bb[b]=-1;
                double v=variance(trial);
                if(!std::isfinite(v) || v>std::max(variance(aa),variance(bb)) || (!open_funding && 2*std::sqrt(v)>.05*equity))continue;
                ++raw;
                if(!affordable(trial))continue;
                ++funded;
                double score=expected/std::max(1.,std::sqrt(v));
                if(score>best){best=score;selected_a=a;selected_b=b;}
            }
            if(selected_a>=0){wanted[selected_a]=1;wanted[selected_b]=-1;core=selected_a;}
        }else if(due){
            int order[P]={0,1,2,3};
            std::stable_sort(order,order+P,[&](int a,int b){
                return std::max(row(d,a)[7],row(d,a)[8])>std::max(row(d,b)[7],row(d,b)[8]);});
            for(int j=0;j<P && sumlots(wanted)<(mode<4?1:mode==6?1:2);++j){
                int p=order[j];const double* r=row(d,p);
                if(side[p] || !r[0] || !std::isfinite(r[6]))continue;
                int s=r[7]>r[8]?1:-1;double confidence=std::max(r[7],r[8]);
                if(confidence<=.45 || std::abs(r[7]-r[8])<.10 || (policy==2 && confidence<.60)
                   || (policy==1 && (s>0?r[11]:r[12])<.55))continue;
                if((overlay==3 || intervention_cold) && cooling[p]){
                    if(events)events[k*P*6+p*6+4]=1;
                    continue;
                }
                ++raw;
                int trial[P];std::copy(wanted,wanted+P,trial);trial[p]=s;
                if(!affordable(trial))continue;
                ++funded;
                const double* pred=e+((((((d*P+p)*2+(s>0?1:0))*2+bps)*2+(policy==3))*evidence_count+3)*3);
                if(std::isfinite(pred[0]) && !(pred[0]>=.55 && std::isfinite(pred[1]) && std::isfinite(pred[2]) && pred[1]-.5*pred[2]>0))continue;
                if(mode==5 && sumlots(trial)>1 && !open_funding){
                    double budget=second_budget_cap>0?std::min(equity,second_budget_cap):equity;
                    if(2*std::sqrt(variance(trial))>.05*budget)continue;
                    if(second_budget_cap>0 && (budget<position_margin(trial,false,false)+cost(trial)
                       || !reserve(trial,budget-cost(trial))))continue;
                }
                std::copy(trial,trial+P,wanted);
                if(mode==6)core=p;
                if(role)core=p;
            }
            if(mode==6 && core>=0 && wanted[core]){
                double best=variance(wanted);int hedge=-1;
                for(int p=0;p<P;++p)if(p!=core && row(d,p)[0]){
                    int trial[P];std::copy(wanted,wanted+P,trial);trial[p]=-wanted[core];
                    double v=variance(trial);
                    if(!std::isfinite(v) || v>=best || (!open_funding && 2*std::sqrt(v)>.05*equity) || !affordable(trial))continue;
                    best=v;hedge=p;
                }
                if(hedge>=0)wanted[hedge]=-wanted[core];
            }
        }
        // Auxiliary decisions are after the primary decision. Never substitute
        // a cheaper core just to make room for the second lot, or add at the
        // same open at which any leg exited. Cash defense can act every day.
        if(role && core>=0 && wanted[core] && side[core] && !any_exit && !forced){
            int chosen=-1,chosen_side=0,kind=0;
            double best_edge=-INFINITY,best_es=NAN,best_mu=NAN,best_prob=NAN;
            double hurdle=.001*equity;
            if(role==1 && defense){wanted[core]=0;reason[core]=8;any_exit=true;if(action)action[4]=1;}
            else if(sumlots(wanted)==1){
                bool can_add=calendar[d] && std::isfinite(hold_utility);
                if(can_add)for(int p=0;p<P;++p)if(p!=core && row(d,p)[0]){
                    const double* r=row(d,p);
                    bool hedge=defense && (role==3 || role==4);
                    bool alpha=!defense && (role==2 || role==4);
                    if(!hedge && !alpha)continue;
                    int s=hedge?-side[core]:(r[7]>r[8]?1:-1);
                    const double* pred=evidence(p,s);const double* tr=tail_row(core,side[core],p,s);
                    double mu=add_mu(p,s),n=known_notional(p);
                    if(!std::isfinite(mu) || !std::isfinite(n) || !std::isfinite(tr[1]) || !std::isfinite(tr[2]) || !std::isfinite(pred[2]))continue;
                    if(alpha && (std::max(r[7],r[8])<=.45 || std::abs(r[7]-r[8])<.10
                       || !std::isfinite(pred[0]) || pred[0]<.60 || pred[1]-.5*pred[2]<=0
                       || (policy==2 && std::max(r[7],r[8])<.60)
                       || (policy==1 && (s>0?r[11]:r[12])<.55)))continue;
                    if(action)action[10]+=1;
                    int trial[P];std::copy(wanted,wanted+P,trial);trial[p]=s;
                    if(!affordable(trial)){if(action)action[14]+=1;continue;}
                    if(action)action[11]+=1;
                    if(tr[2]>.05*equity || (alpha && tr[1]>1.25*tr[0]) || (hedge && tr[1]>.90*tr[0]))continue;
                    if(action)action[12]+=1;
                    double edge=hedge?core_mu+mu-.5*tr[1]-std::max(0.,hold_utility):mu-.5*std::max(0.,tr[1]-tr[0]);
                    double required=std::max(hurdle,6*fee*n);
                    if(edge<=required || edge<=best_edge)continue;
                    chosen=p;chosen_side=s;kind=hedge?2:1;best_edge=edge;best_es=tr[1];best_mu=mu;best_prob=pred[0];
                }
                if(chosen>=0){wanted[chosen]=chosen_side;aux=chosen;aux_kind=kind;
                    if(action){action[1]=aux;action[2]=kind;action[4]=kind+1;action[7]=best_es;
                        action[8]=best_mu;action[9]=best_edge;action[13]=best_prob;}}
                else if(role==4 && defense && std::isfinite(hold_utility) && hold_utility < -hurdle){
                    wanted[core]=0;reason[core]=8;any_exit=true;if(action)action[4]=1;
                }
            }
        }
        if(raw){++demand;if(!funded)++blocked;}
        if(forced){++forced_count;std::fill(wanted,wanted+P,0);}
        // Actual order fees and margin still checked after roll/exit decisions.
        if(!open_funding && sumlots(wanted) && equity<position_margin(wanted,false,false)+cost(wanted)){
            for(int p=0;p<P;++p)if(wanted[p])reason[p]=6;
            std::fill(wanted,wanted+P,0);
        }
        double costs=0,gross=0,settle_pnl=0;
        for(int p=0;p<P;++p){const double* r=row(d,p);
            bool unchanged=side[p] && wanted[p]==side[p] && code[p]==(int)r[13];
            if(!unchanged){
                if(side[p])leg_fee[p]+=mark[p]*fee;
                if(wanted[p])leg_fee[p]+=r[1]*r[4]*fee;
            }
            if(wanted[p]){
                if(!side[p]){opened[p]=d;streak[p]=0;episode_pnl[p]=0;limit[p]=(r[14]==wanted[p]?20:r[14]==0?10:5);++trades;++entry_count;reason[p]=1;}
                gross+=wanted[p]*(r[2]-r[1])*r[4];
                settle_pnl+=wanted[p]*(r[3]-r[1])*r[4];
                leg_pnl[p]=wanted[p]*(r[2]-r[1])*r[4];
            }
            costs+=leg_fee[p];
            episode_pnl[p]+=leg_pnl[p]-leg_fee[p];
            if(events){double* ev=events+k*P*6+p*6;
                ev[3]=cooling[p];ev[5]=recovered[p];}
        }
        double open_buffer=equity-costs-position_margin(wanted,false,false);
        double settle_buffer=equity-costs+settle_pnl-position_margin(wanted,true,false);
        force_flat=!open_funding && sumlots(wanted) && settle_buffer<0;
        if(force_flat)++breaches;
        if(sumlots(wanted))++active;
        double pnl=gross-costs;equity+=pnl;
        for(int p=0;p<P;++p){side[p]=wanted[p];code[p]=side[p]?(int)row(d,p)[13]:-1;mark[p]=side[p]?row(d,p)[2]*row(d,p)[4]:0.;}
        if(role){
            if(aux>=0 && !side[aux]){aux=-1;aux_kind=0;}
            if(core>=0 && !side[core])core=-1;
            if(action)action[15]=core;
        }
        if(k==count-1){
            for(int p=0;p<P;++p)if(side[p]){double c=mark[p]*fee;leg_fee[p]+=c;costs+=c;equity-=c;pnl-=c;}
        }
        fees+=costs;peak=std::max(peak,equity);dd=std::min(dd,equity/peak-1);
        if(trace){double* t=trace+k*W;
            t[0]=pnl;t[1]=equity;t[2]=sumlots(side);t[3]=costs;t[4]=forced;t[5]=force_flat;
            t[6]=raw;t[7]=funded;t[8]=std::min(open_buffer,settle_buffer);t[9]=entry_count;
            for(int p=0;p<P;++p){t[10+p]=code[p];t[14+p]=side[p];t[18+p]=reason[p];t[22+p]=leg_pnl[p]-leg_fee[p];t[26+p]=leg_fee[p];t[30+p]=side[p]?opened[p]:-1;}
        }
    }
    out[0]=equity/capital-1;out[1]=dd;out[2]=trades;out[3]=active;out[4]=forced_count;
    out[5]=demand;out[6]=blocked;out[7]=breaches;out[8]=fees;
    return 0;
}

extern "C" int portfolio_replay(const double* x,const double* f,const double* e,
 const double* cov,const int* calendar,const int* schedule,int days,int start,int count,
 int bps,int evidence_count,int margin_mode,double capital,double fee,double margin,double second_budget_cap,
 double* out,double* trace){
    return portfolio_impl(x,f,e,cov,calendar,schedule,days,start,count,bps,evidence_count,
        margin_mode,capital,fee,margin,second_budget_cap,out,trace,nullptr,0,nullptr,nullptr,0,nullptr);
}

extern "C" int volatility_replay(const double* x,const double* f,const double* e,
 const double* cov,const double* vol,const int* calendar,const int* schedule,int days,int start,int count,
 int bps,int evidence_count,int margin_mode,int overlay,double capital,double fee,double margin,double second_budget_cap,
 double* out,double* trace,double* events){
    if(overlay<0 || overlay>3 || (overlay && !vol))return 4;
    return portfolio_impl(x,f,e,cov,calendar,schedule,days,start,count,bps,evidence_count,
        margin_mode,capital,fee,margin,second_budget_cap,out,trace,vol,overlay,events,nullptr,0,nullptr);
}

extern "C" int auxiliary_replay(const double* x,const double* f,const double* e,
 const double* cov,const double* vol,const double* tail,const int* calendar,const int* schedule,
 int days,int start,int count,int bps,int evidence_count,int margin_mode,int role,
 double capital,double fee,double margin,double second_budget_cap,double* out,double* trace,double* actions){
    if(role<0 || role>4 || (role && (!vol || !tail)))return 5;
    return portfolio_impl(x,f,e,cov,calendar,schedule,days,start,count,bps,evidence_count,
        margin_mode,capital,fee,margin,second_budget_cap,out,trace,vol,0,nullptr,tail,role,actions);
}

extern "C" int intervention_replay(const double* x,const double* f,const double* e,
 const double* cov,const double* vol,const int* calendar,const int* schedule,
 int days,int start,int count,int bps,int evidence_count,int margin_mode,int intervention,int cold,
 double capital,double fee,double margin,double second_budget_cap,double* out,double* trace){
    if(cold<0 || cold>1 || (cold && !vol))return 6;
    return portfolio_impl(x,f,e,cov,calendar,schedule,days,start,count,bps,evidence_count,
        margin_mode,capital,fee,margin,second_budget_cap,out,trace,vol,0,nullptr,nullptr,0,nullptr,intervention,cold);
}

// Separate ABI: legacy calls always retain their capital checks. No auxiliary
// selector is enabled here: its equity-dependent utility needs its own study.
extern "C" int open_funding_replay(const double* x,const double* f,const double* e,
 const double* cov,const double* vol,const int* calendar,const int* schedule,int days,int start,int count,
 int bps,int evidence_count,int margin_mode,int overlay,double capital,double fee,double margin,double second_budget_cap,
 double* out,double* trace,double* events){
    if(overlay<0 || overlay>3 || (overlay && !vol) || second_budget_cap!=0)return 7;
    return portfolio_impl(x,f,e,cov,calendar,schedule,days,start,count,bps,evidence_count,
        margin_mode,capital,fee,margin,0.,out,trace,vol,overlay,events,nullptr,0,nullptr,-1,false,true);
}
