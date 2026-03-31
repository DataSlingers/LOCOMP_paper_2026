import sys 
sys.path.append('..')
from func.simulation_classification import *
from func.existing_methods_classification import *
from func.ML_models import *
from func.LOCO_regression import *
from func.LOCO_classification import *
import pickle
import pandas as pd
import sys
import warnings
warnings.filterwarnings("ignore")
import os.path


### PARAMETERS 
func_name = sys.argv[1]
generate = sys.argv[2]
size=sys.argv[3]

Ns = [100,250,500,750,1000,2000,1250,1500,1750,2000]
N=Ns[int(size)]

print('base model: '+func_name )
print('data sim: '+generate )
print('N: '+ str(N))

M = 50
N1 = 10000
B = 10000
alpha = 0.1
niter = 100


### base models 
fit_funcs = {
    'DecisionTreeClass':DecisionTreeClass,
    'logitridgecv':logitridgecv,
    'logitridge':logitridge,
    'RFclass':RFclass,
    'kernelSVC':kernelSVC,
    'kernelSVCCV':kernelSVCCV
        }

def run_coverage_class_optimal(func_name,generate,N):

    fit_func=fit_funcs[func_name]
    if fit_func==DecisionTreeClass:
        fit_func_2=RFclass
    if fit_func==logitridge:
        fit_func_2=logitridgecv
    if fit_func==kernelSVC:
        fit_func_2=kernelSVCCV        
        
    for size in [[0.5,'power8'],['sqrt','sqrt']]:
        m_ratio,n_ratio = size[0],size[1]    

        if m_ratio == 'sqrt':
            m_ratioo = np.sqrt(M)/M
            n_ratioo = np.sqrt(N)/N
        if n_ratio == 'power8':
            m_ratioo = m_ratio
            n_ratioo = (N**0.8)/N
                

        alpha= 0.1
        fpath1 = 'results/loco_mp_coverage/locomp_cov_class_s_'+generate+'_'+fit_func.__name__+'_'+str(n_ratio)+'_'+str(m_ratio)+'_N'+str(N)+'_M'+str(M)+'_N1'+str(N1)+'_B'+str(B)+'.pkl'
        fpath2 = 'results/loco_split_coverage/locosplit_cov_class_s_'+generate+'_'+fit_func.__name__+'_N'+str(N)+'_M'+str(M)+'_N1'+str(N1)+'.pkl'
        fpath3 = 'results/loco_splitmp_coverage/locosplitmp_cov_class_s_'+generate+'_'+fit_func.__name__+'_'+str(n_ratio)+'_'+str(m_ratio)+'_N'+str(N)+'_M'+str(M)+'_N1'+str(N1)+'_B'+str(B)+'.pkl'

        print(fpath1)
        print(fpath2)
        print(fpath3)

        run_locomp = False
        run_locosplit = False
        run_locosplitmp = False
        
        res_split = {}
        res = {}
        res_splitmp = {}
        
        if not os.path.isfile(fpath1):
            run_locomp = True
        else:
            res = pd.read_pickle(fpath1)
            if len(res) >= niter:
                run_locomp = False
            else:
                run_locomp = True          
            
        if not os.path.isfile(fpath2):
            run_locosplit = True
            print(fpath2)
        else:
            res_split = pd.read_pickle(fpath2)
            if len(res_split) >= niter:
                run_locosplit = False
            else:
                run_locosplit = True                  
                print(fpath2)
 
        
        if not os.path.isfile(fpath3):
            run_locosplitmp = True
        else:
            res_splitmp = pd.read_pickle(fpath3)
            if len(res_splitmp) >= niter:
                run_locosplitmp = False
            else:
                run_locosplitmp = True          
        
        print(run_locosplit)
        print(len(res_split))
        for itrial in range(niter):
#             print(itrial)
            if generate=='l_interact':
                X,Y,X1,Y1 = SimulinearInteractionClass(N,M,N1,seed = 123*itrial+456)
            if generate=='n_interact':
                X,Y,X1,Y1 = SimuNonlinearInteractionClass(N,M,N1,seed = 123*itrial+456)

            if generate=='linear':
                X,Y,X1,Y1 = SimuLinearClass2(N,M,N1,seed = 123*itrial+456)
            if generate=='nonlinear':
                X,Y,X1,Y1 = SimuNonlinearClass2(N,M,N1,seed = 123*itrial+456)

            
            if run_locomp and (not itrial in res):
                res[itrial] = LOCOMPClass(X,Y,X1,Y1, n_ratioo,m_ratioo,B,fit_func,selected_features=[2,6],alpha=0.1,bonf=False,target=True,buffer_c=0)
                f = open(fpath1,'wb')
                pickle.dump(res,f)
                f.close()

            if run_locosplit and (not itrial in res_split):
                print('locosplit')
                ## LOCO Split
                res_split[itrial] = LOCOSplitClass(X,Y,X1,Y1, fit_func_2, selected_features=[2,6],alpha=0.1,bonf=False,target=True,splitrate=0.75)
                f = open(fpath2,'wb')
                pickle.dump(res_split,f)
                f.close()


            if run_locosplitmp and (not itrial in res_splitmp):
                print('loco splitmp')
                ## LOCO Split
                n_ratio_s = n_ratio0/0.75
                res_splitmp[itrial] = LOCOsplitMPClass(X,Y, n_ratio_s,m_ratioo,B, fit_func, selected_features=[2,6],alpha=0.1,bonf=False,splitrate=0.75)
                f = open(fpath3,'wb')
                pickle.dump(res_splitmp,f)
                f.close()

print('start')                
run_coverage_class_optimal(func_name,generate,N)
print('end')                







