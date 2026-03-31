import numpy as np
import pandas as pd
from scipy.stats import *
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
import numpy.random as r
from scipy.stats import *
from random import sample

from joblib import Parallel, delayed
# def LOCOMPReg(X,Y,n_ratio,m_ratio,B,fit_func, selected_features=[0],alpha=0.1,bonf=True):

#     N=len(X)
#     M = len(X[0])

#     [predictions,in_mp_obs,in_mp_feature]= predictMP(X,Y,X,n_ratio,m_ratio,B,fit_func)
#     predictions_train = predictions



#     # Re-fit after dropping each feature
#     zeros=False

#     #############################
#     ## Find LOO
#     ############################
#     diff= []
#     b_keep = pd.DataFrame(~in_mp_obs).apply(lambda i: np.array(i[i].index))
#     for i in range(N):
#         sel_2 = np.array(sample(list(b_keep[i]),20))
#         sel_2.shape = (2,10)
#         diff.append(np.square(predictions_train[sel_2[0],i] - predictions_train[sel_2[1],i]).mean())
#          ##################################

#     resids_LOO = list(map(lambda i: np.abs(Y[i] - predictions_train[b_keep[i],i].mean()),range(N)))


#     ################################
#     ######## FIND LOCO
#     #############################
#     def get_loco(i,j):
#         b_keep_f = list(set(np.argwhere(~(in_mp_feature[:,j])).reshape(-1)) & set(np.argwhere(~(in_mp_obs[:,i])).reshape(-1)))
#         return predictions_train[b_keep_f,i].mean()
    
#     if len(selected_features)==0:
#         ff = list(range(M))
#     else:
#         ff=selected_features
#     results = Parallel(n_jobs=-1)(delayed(get_loco)(i,j) for i in range(N) for j in range(M))
#     ress = pd.DataFrame(results)
#     ress['i'] = np.repeat(range(N),M)
#     ress['j'] = np.tile(range(M),N)
#     ress['true_y'] = np.repeat(Y,M)
     
#     ress['resid_loco'] =np.abs(ress['true_y'] - ress[0])
#     ress['resid_loo'] = np.repeat(resids_LOO,M)
#     ress['zz'] = ress['resid_loco'] -ress['resid_loo']


#     inf_z = np.zeros((len(ff),4))
#     for idd,j in enumerate(ff): 
#         inf_z[idd] = ztest(ress[ress.j==idd].zz,alpha,MM=len(ff),bonf_correct =bonf)

#     ###########################
#     res= {}
#     res['loco_ci']=inf_z
#     res['info']=ress
#     res['diff']=diff
#     return res    
def EstimateStb1(X, Y, predictions, in_mp_obs, in_mp_feature, B,fit_func, K_stb=500):
    N = len(X)
    stb = []
    # randomly select K_stb minipatches that are already trained
    MP_set = sample(list(range(B)), K_stb)
    for k in MP_set:
        idx_I1 = list(np.where(in_mp_obs[k])[0])
        idx_F = list(np.where(in_mp_feature[k])[0])
        i1 = sample(idx_I1, 1)[0]
        i2 = sample(list(np.where(~in_mp_obs[k])[0]),1)[0]
        idx_I2 = idx_I1.copy()
        idx_I2[np.where(idx_I2 == i1)[0][0]] = i2      
        # idx_I2 is the same as idx_I1 except it changes i1 to i2 (i2 is different i1, not included in idx_I1)

        idx_I = np.union1d(idx_I1, idx_I2)
        # test_idx includes samples out of both idx_I1 and idx_I2
        idx_all = set([i for i in range(N)])
        test_idx = list(idx_all- set(idx_I))
        x_mp = X[np.ix_(idx_I2, idx_F)]
        y_mp = Y[np.ix_(idx_I2)]
        # train base model on newly formed minipatch 
        predictions_tilde = fit_func(x_mp,y_mp,X[:, idx_F])
        # check squared difference between two MP predictors; average over out-of-patch samples (test_idx)
        stb.append(np.square(predictions[k, test_idx] - predictions_tilde[test_idx]).mean())
    return stb


def LOCOMPReg(X,Y,X1,Y1,n_ratio,m_ratio,B,fit_func, selected_features=[0],alpha=0.1,bonf=True,target=True, buffer_c =0):

    N=len(X)
    M = len(X[0])

    [predictions,in_mp_obs,in_mp_feature]= predictMP(X,Y,np.vstack((X,X1)),n_ratio,m_ratio,B,fit_func)
    predictions_train = predictions[:,:N]
    predictions_test = predictions[:,N:]
    
    mse_train = np.mean((Y-predictions_train.mean(0))**2)
    mse_test = np.mean((Y1-predictions_test.mean(0))**2)
    

    # Re-fit after dropping each feature
    zeros=False
    

    #############################
    ## Find LOO
    ############################
#     diff= []
#     for i in range(N):
#         sel_2 = np.array(sample(list(b_keep[i]),20))
#         sel_2.shape = (2,10)
#         diff.append(np.square(predictions_train[sel_2[0],i] - predictions_train[sel_2[1],i]).mean())
#          ##################################

    b_keep = pd.DataFrame(~in_mp_obs).apply(lambda i: np.array(i[i].index))
    resids_LOO = list(map(lambda i: np.abs(Y[i] - predictions_train[b_keep[i],i].mean()),range(N)))


    ################################
    ######## FIND LOCO
    #############################
    def get_loco(i,j):
        b_keep_f = list(set(np.argwhere(~(in_mp_feature[:,j])).reshape(-1)) & set(np.argwhere(~(in_mp_obs[:,i])).reshape(-1)))
        return predictions_train[b_keep_f,i].mean()
    
    if len(selected_features)==0:
        ff = list(range(M))
    else:
        ff=selected_features
        
    results = Parallel(n_jobs=-1)(delayed(get_loco)(i,j) for i in range(N) for j in range(M))
    ress = pd.DataFrame(results)
    ress['i'] = np.repeat(range(N),M)
    ress['j'] = np.tile(range(M),N)
    ress['true_y'] = np.repeat(Y,M)
     
    ress['resid_loco'] =np.abs(ress['true_y'] - ress[0])
    ress['resid_loo'] = np.repeat(resids_LOO,M)
    ress['zz'] = ress['resid_loco'] -ress['resid_loo']


 
    #################################
    ## Caculate target 
    ##################################
        
    ######################################
    ## average test yhat 
    #########################################
    if target==True:
        uhat_test=predictions_test.mean(0)
        ## leave-j-out yhat
        target,err1,err2={},{},{}
        for idd,j in enumerate(ff): 
            b_keep_f = list(set(np.argwhere(~(in_mp_feature[:,j])).reshape(-1)))
            uhat_j_test= predictions_test[b_keep_f,:].mean(0)
            err1[j] = np.mean(np.abs(Y1-uhat_j_test))
            err2[j] = np.mean(np.abs(Y1-uhat_test))
            target[j] = err1[j]-err2[j]
    else:
        target = []


    stb = []
    if target == True:
        stb = EstimateStb1(X, Y, predictions, in_mp_obs, in_mp_feature, B, fit_func,K_stb=50)
        stb_est = np.mean(stb)
        eps = buffer_c*np.sqrt(stb_est)*n_ratio*np.log(N)
        print('add buffer'+str((eps)))  
    else:
        eps=0
        stb = []
        
    coverage = {}
    inf_z = np.zeros((len(ff),4))
    for idd,j in enumerate(ff): 
        inf_z[idd] = ztest(ress[ress.j==j].zz,alpha,MM=len(ff),bonf_correct =bonf,eps=eps)
        ci = inf_z[idd]
        lb = ci[2]
        ub = ci[3]
        if target:
            coverage[j] = target[j]>=lb and target[j]<=ub
    
    
    ###########################
    res= {}
    res['target']=target
    res['loco_ci']=inf_z
    res['n_ratio']=n_ratio
    res['N']=N
    res['M']=M
    res['m_ratio']=m_ratio
    res['coverage']=coverage
    res['stb']=stb
    res['eps']=eps
    res['info']=ress
    # res['diff']=diff
    res['mse_train']=mse_train
    res['mse_test']=mse_test
    
    return res   



def ztest(z,alpha=0.1,MM=1,bonf_correct=True,eps=0):
    try:
        s = np.std(z)
    except:
        return [0,0,0,0]
    
    l = len(z)
    s = np.std(z)/np.sqrt(l)
    
    s = max(s,eps)
    
    if s==0:
        return [0,0,0,0]
    
    m = np.mean(z)
    pval1 = 1-norm.cdf(m/s)

    pval2 = 2*(1-norm.cdf(np.abs(m/s)))

    # Apply Bonferroni correction for M tests
    if bonf_correct:
        pval1= min(MM*pval1,1)
        pval2= min(MM*pval2,1)
        alpha = alpha/MM
    q = norm.ppf(1-alpha/2)
    left  = m - q*s
    right = m + q*s
    return [pval1,pval2, left,right]



def buffered_ci(res,selected_features,buffer_c,bonf=True):
    target=res['target']
    ress=res['info']
    n_ratio = res['n_ratio']
    m_ratio = res['m_ratio']
    stb = res['stb']
    n_ratio = res['n_ratio']
    N = res['N']
    M = res['M']

    stb_est = np.mean(stb)
    print(stb_est)
    print(stb_est)
    print(stb_est)
    eps = buffer_c*np.sqrt(stb_est)*n_ratio*np.log(N)
    #eps = buffer_c*Bhat*n_ratio*np.log(N)
    print('add buffer'+str((eps)))  
    
    if len(selected_features)==0:
        ff = list(range(M))
    else:
        ff=selected_features
    coverage = {}
    inf_z = np.zeros((len(ff),4))
    for idd,j in enumerate(ff): 
        inf_z[idd] = ztest(ress[ress.j==j].zz,alpha=0.1,MM=len(ff),bonf_correct =bonf,eps=eps)
        ci = inf_z[idd]
        lb = ci[2]
        ub = ci[3]
        coverage[j] = target[j]>=lb and target[j]<=ub

    res= {}
    res['target']=target
    res['loco_ci']=inf_z
    res['n_ratio']=n_ratio
    res['N']=N
    res['M']=M
    res['m_ratio']=m_ratio
    res['coverage']=coverage
    res['eps']=eps
    res['info']=ress
    #res['diff']=diff
    res['stb']=stb
    
    return res    

def buildMP(X,Y,n_ratio,m_ratio):
    N = len(X)
    M = len(X[0])
    n = int(np.round(n_ratio * N))
    m = int(np.round(m_ratio * M))
    r = np.random.RandomState()
    ## index of minipatch
    idx_I = np.sort(r.choice(N, size=n, replace=False)) # uniform sampling of subset of observations
    idx_F = np.sort(r.choice(M, size=m, replace=False)) # uniform sampling of subset of features
    ## record which obs/features are subsampled 
    x_mp=X[np.ix_(idx_I, idx_F)]
    y_mp=Y[np.ix_(idx_I)]
    return [idx_I,idx_F,x_mp,y_mp]
def predictMP(X,Y,X1, n_ratio,m_ratio,B,fit_func):
    N = len(X)
    M = len(X[0])
    N1 = len(X1)
    in_mp_obs,in_mp_feature = np.zeros((B,N),dtype=bool),np.zeros((B,M),dtype=bool)
    predictions=[]
    for b in range(B):        
        [idx_I,idx_F,x_mp,y_mp] = buildMP(X,Y,n_ratio,m_ratio)
        predictions.append(fit_func(x_mp,y_mp,X1[:, idx_F]))
        in_mp_obs[b,idx_I]=True
        in_mp_feature[b,idx_F]=True  
    return [np.array(predictions),in_mp_obs,in_mp_feature]


# def ztest(z,alpha,MM=1,bonf_correct=True):
#     try:
#         s = np.std(z)
#     except:
#         return [0,0,0,0]
    
#     l = len(z)
#     s = np.std(z)
#     if s==0:
#         return [0,0,0,0]
#     m = np.mean(z)
#     pval1 = 1-norm.cdf(m/s*np.sqrt(l))

#     pval2 = 2*(1-norm.cdf(np.abs(m/s*np.sqrt(l))))

#     # Apply Bonferroni correction for M tests
#     if bonf_correct:
#         pval1= min(MM*pval1,1)
#         pval2= min(MM*pval2,1)
#         alpha = alpha/MM
#     q = norm.ppf(1-alpha/2)
#     left  = m - q*s/np.sqrt(l)
#     right = m + q*s/np.sqrt(l)
#     return [pval1,pval2, left,right]

