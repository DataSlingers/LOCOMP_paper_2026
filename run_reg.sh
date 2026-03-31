for fit in ridge DecisionTreeReg kernelridge
do
     for generate in linear nonlinear correlated 
        do
            for size in 0 1 2 3 4 5 6 7 8 9 
               do
                       
       nohup python3 -u coverage_reg.py $fit $generate $size > loco_reg$fit$generate$size.log &
       done
    done
done
