for fit in logitridge DecisionTreeClass kernelSVC
do
     for generate in nonlinear linear correlated 
        do
            for size in 0 1 2 3 4 5 6 7 8 9 
               do
                       
       nohup python3 -u coverage_class.py $fit $generate $size > loco_class$fit$generate$size.log &
       done
    done
done
