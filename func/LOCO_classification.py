import numpy as np
import pandas as pd
from scipy.stats import *
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
import numpy.random as r
from scipy.stats import *
from random import sample

from joblib import Parallel, delayed
def EstimateStb1Class(X, Y, predictions, in_mp_obs, in_mp_feature, B,fit_func, K_stb=500):
    clas=np.unique(Y)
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
        mdl_tilde = fit_func(x_mp,y_mp)
        
        predictions_tilde = pd.DataFrame(mdl_tilde.predict_proba(X[:, idx_F]), columns=list(set(y_mp)))
        for i in (clas):
            if i not in predictions_tilde.columns:
                predictions_tilde[i]=0
        predictions_tilde = np.array(predictions_tilde)
    ############################################
    
        # check squared difference between two MP predictors; average over out-of-patch samples (test_idx)
        stb.append(np.square(predictions[k, test_idx] - predictions_tilde[test_idx]).mean())
    return stb


def LOCOMPClass(X,Y, X1,Y1,n_ratio,m_ratio,B,fit_func,selected_features=[0],alpha=0.1,bonf=False,target=True, buffer_c =0):
    N=len(X)
    M = len(X[0])
    clas=np.unique(Y)
    [predictions,in_mp_obs,in_mp_feature]= predictMPClass(X,Y,np.vstack((X,X1)),n_ratio,m_ratio,B,fit_func)
    
    predictions_train = predictions[:,:N]
    predictions_test = predictions[:,N:]

    acc_train = np.mean(Y==predictions_train.mean(0).argmax(1))
    acc_test = np.mean(Y1==predictions_test.mean(0).argmax(1))
        
    
    zeros=False
    stb = []
    if target == True:
        stb = EstimateStb1Class(X, Y, predictions, in_mp_obs, in_mp_feature, B, fit_func,K_stb=50)
        stb_est = np.mean(stb)
        eps = buffer_c*np.sqrt(stb_est)*n_ratio*np.log(N)
        print('add buffer'+str((eps)))  
    else:
        eps=0
        stb = []
    
    #############################
    ## Find LOO
    ############################
#     diff= []
#     for i in range(N):
#         #####################
#         ###### estimate B
#         sel_2 = np.array(sample(list(b_keep[i]),20))
#         sel_2.shape = (2,10)
#         diff.append(np.square(predictions_train[sel_2[0],i][:,0] - predictions_train[sel_2[1],i][:,0]).mean())

    b_keep = pd.DataFrame(~in_mp_obs).apply(lambda i: np.array(i[i].index))
    with_j = map(lambda i: predictions_train[b_keep[i],i].mean(0),range(N))
    with_j = pd.DataFrame(list(with_j), columns=clas)
    resids_LOO = getNC(Y, with_j)

    ################################
    ######## FIND LOCO
    #############################
    def get_loco(i,j):
        b_keep_f = list(set(np.argwhere(~(in_mp_feature[:,j])).reshape(-1)) & set(np.argwhere(~(in_mp_obs[:,i])).reshape(-1)))
        return predictions_train[b_keep_f,i].mean(0)

    if len(selected_features)==0:
        ff = list(range(M))
    else:
        ff=selected_features
    results = Parallel(n_jobs=-1)(delayed(get_loco)(i,j) for i in range(N) for j in range(M))
    ress = pd.DataFrame(results)
    ress['i'] = np.repeat(range(N),M)
    ress['j'] = np.tile(range(M),N)
    ress['true_y'] = np.repeat(Y,M)
    ress['resid_loco'] = getNC(ress['true_y'], ress[[0,1]])
    ress['resid_loo'] = np.repeat(resids_LOO,M)
    ress['zz'] = ress['resid_loco'] -ress['resid_loo']






    #################################
    ## Caculate target 
    ##################################
        
    ######################################
    ## average test yhat 
    #########################################
    if target==True:
        uhat_test = pd.DataFrame(predictions_test.mean(0),columns=clas)
        ## leave-j-out yhat
        target,err1,err2={},{},{}
        for idd,j in enumerate(ff): 
            b_keep_f = list(set(np.argwhere(~(in_mp_feature[:,j])).reshape(-1)))
            uhat_j_test= pd.DataFrame(predictions_test[b_keep_f,:].mean(0),columns=clas)
            resids_LOO = getNC(Y, with_j)
            err1[j] = np.mean(getNC(Y1,uhat_j_test))
            err2[j] = np.mean(getNC(Y1,uhat_test))
            target[j] = err1[j]-err2[j]

    else:
        target = []
        eps = 0




        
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
    res['acc_train']=acc_train
    res['acc_test']=acc_test
    return res

    
def getNC(true_y,prob,method = 'prob1'):
    if method=='prob2':
        if len(true_y)==1:
            true_y=true_y[0]
            py=prob[true_y]
            pz = max(prob.drop(true_y,axis=1))
            nc = (1- py+pz)/2
        else:
            py=[prob[item][i] for i,item in enumerate(true_y)] ##prob of true label
            pz=[max(prob.iloc[i].drop(true_y[i])) for i in range(len(true_y))] ## max prob of other label 
            nc = [(1- py[i]+pz[i])/2 for i in range(len(py))]
    if method=='prob1':
        if len(true_y)==1:
            true_y=int(true_y[0])
            py=prob[true_y]
            nc = (1- py)
        else:
            py=[prob[item][i] for i,item in enumerate(true_y)] ##prob of true label
            nc = [(1- py[i]) for i in range(len(py))]
    return np.array(nc)


def buildMPClass(X,Y,n_ratio,m_ratio):
    N = len(X)
    M = len(X[0])
    n = int(np.ceil(n_ratio * N))
    m = int(np.ceil(m_ratio * M))
    r = np.random.RandomState()
    ## index of minipatch
    #3 stratified sampling
    Y_pd=pd.DataFrame(Y.reshape((len(Y),1)))

    idx_I =Y_pd.groupby(0, group_keys=False).apply(lambda x: x.sample(frac=n_ratio))
    idx_I = np.sort(list(idx_I.index)) # stratified sampling of subset of observations
    idx_F = np.sort(r.choice(M, size=m, replace=False)) # uniform sampling of subset of features
    ## record which obs/features are subsampled 
    x_mp=X[np.ix_(idx_I, idx_F)]
    y_mp=Y[np.ix_(idx_I)]
    return [idx_I,idx_F,x_mp,y_mp]



def predictMPClass(X,Y,X1, n_ratio,m_ratio,B,fit_func):
    N = len(X)
    M = len(X[0])
    N1 = len(X1)
    clas=set(Y)

    in_mp_obs,in_mp_feature = np.zeros((B,N),dtype=bool),np.zeros((B,M),dtype=bool)
    predictions=[]
    for b in range(B):
        [idx_I,idx_F,x_mp,y_mp] = buildMPClass(X,Y,n_ratio,m_ratio)
        model = fit_func(x_mp,y_mp)
        prob = pd.DataFrame(model.predict_proba(X1[:, idx_F]), columns=list(set(y_mp)))
        for i in (clas):
            if i not in prob.columns:
                prob[i]=0
    ############################################
        predictions.append(np.array(prob))
        in_mp_obs[b,idx_I]=True
        in_mp_feature[b,idx_F]=True  
    return [np.array(predictions),in_mp_obs,in_mp_feature]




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


## mean inference 
def getNC(true_y,prob,method = 'prob1'):
    if method=='prob2':
        if len(true_y)==1:
            true_y=true_y[0]
            py=prob[true_y]
            pz = max(prob.drop(true_y,axis=1))
            nc = (1- py+pz)/2
        else:
            py=[prob[item][i] for i,item in enumerate(true_y)] ##prob of true label
            pz=[max(prob.iloc[i].drop(true_y[i])) for i in range(len(true_y))] ## max prob of other label 
            nc = [(1- py[i]+pz[i])/2 for i in range(len(py))]
    if method=='prob1':
        if len(true_y)==1:
            true_y=int(true_y[0])
            py=prob[true_y]
            nc = (1- py)
        else:
            py=[prob[item][i] for i,item in enumerate(true_y)] ##prob of true label
            nc = [(1- py[i]) for i in range(len(py))]
    return np.array(nc)
