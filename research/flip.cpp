#include <array>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>
#include <algorithm>
using namespace std;
using Form=array<int,18>;
using Term=array<Form,3>;
using Scheme=vector<Term>;
int dimension;
mt19937 engine(75);
int pick(int count){return engine()%count;}
int sign(){return pick(2)?1:-1;}
bool add(Form& dest,const Form& src,int factor,int limit){
    for(int idx=0;idx<dimension;idx++){
        dest[idx]+=factor*src[idx];
        if(abs(dest[idx])>limit)return false;
    }
    return true;
}
int aligned(const Form& left,const Form& right){
    if(left==right)return 1;
    for(int idx=0;idx<dimension;idx++)if(left[idx]!=-right[idx])return 0;
    return -1;
}
bool move_pair(Scheme& terms,int first,int second,int axis,int limit,bool plus){
    int next=(axis+1+pick(2))%3, last=3-axis-next;
    Term left=terms[first],right=terms[second],extra=left;
    int scale=aligned(left[axis],right[axis]);
    if(!scale){
        if(!plus)return false;
        scale=sign();
        if(!add(extra[axis],right[axis],-scale,limit))return false;
        left[axis]={};add(left[axis],right[axis],scale,limit);
    }else{
        for(int other:{next,last}){
            int ratio=aligned(left[other],right[other]);
            if(!ratio)continue;
            int out=3-axis-other;
            if(!add(left[out],right[out],scale*ratio,limit))return false;
            terms[first]=left;
            terms.erase(terms.begin()+second);
            if(left[out]==Form{})terms.erase(terms.begin()+first-(second<first));
            return true;
        }
        plus=false;
    }
    int direction=sign();
    if(!add(left[next],right[next],direction,limit)||!add(right[last],left[last],-scale*direction,limit))return false;
    if(plus)terms.push_back(extra);
    terms[first]=left;terms[second]=right;
    return true;
}
int main(int argc,char** argv){
    if(argc!=3)return 1;
    int rank,den;
    ifstream input(string(argv[1])+".seed");
    if(!(input>>rank>>dimension>>den))return 2;
    Scheme best(rank);
    for(auto& term:best)for(auto& form:term)for(int idx=0;idx<dimension;idx++)input>>form[idx];
    for(int restart=0;restart<atoi(argv[2]);restart++){
        Scheme current=best;
        int cap=best.size()+1+pick(7),limit=den>1?2*den:1+pick(3);
        for(int iteration=0;iteration<15000;iteration++){
            int first=pick(current.size()),axis=pick(3),second=pick(current.size());
            if(second==first)continue;
            bool plus=current.size()<cap && pick(100)==0;
            if(!plus){
                int count=current.size();
                while(count-- && (second==first || !aligned(current[first][axis],current[second][axis])))second=(second+1)%current.size();
                if(count<0)continue;
            }
            if(!move_pair(current,first,second,axis,limit,plus))continue;
            if(current.size()<best.size()){
                best=current;
                cout<<argv[1]<<' '<<restart<<' '<<best.size()<<endl;
                ofstream output(string(argv[1])+".best");
                output<<best.size()<<' '<<dimension<<' '<<den<<'\n';
                for(auto& term:best){for(auto& form:term)for(int idx=0;idx<dimension;idx++)output<<form[idx]<<' ';output<<'\n';}
            }
        }
    }
}
