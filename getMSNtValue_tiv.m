clc;
clear;
% The subject's group assignment (healthy control = 1, patient group = 2), age.

% and gender information (male = 1, female = 2).。

group = readmatrix('group.xlsx');
age = readmatrix('age.xlsx');
sex = readmatrix('sex.xlsx');
eTIV = readmatrix('eTIV.xlsx');

nregs=68; 
nsubs=length(group); 

dirinfoHC = dir('D:\data\output\StruFeature HC\');
allStruFeatureHC = zeros(79,5,68); 
for i = 3:length(dirinfoHC)

    csvName = dirinfoHC(i).name;
    csvPathName = ['D:\data\output\StruFeature HC\',csvName]; 
    struFeatureHC = readmatrix(csvPathName);
    struFeatureHC(:,1) = [];

    
    A = struFeatureHC;
    struFeatureHC = Normalization(A);
    allStruFeatureHC(:,i-2,:) = struFeatureHC;

end

dirinfoPT = dir('D:\data\output\StruFeature PT\');
allStruFeaturePT = zeros(170,5,68);
for i = 3:length(dirinfoPT)

    csvName = dirinfoPT(i).name;
    csvPathName = ['D:\data\output\StruFeature PT\',csvName]; 
    struFeaturePT = readmatrix(csvPathName);
    struFeaturePT(:,1) = [];

    
    A = struFeaturePT;
    struFeaturePT = Normalization(A);
    allStruFeaturePT(:,i-2,:) = struFeaturePT;

end

HCMSN=cell(1,size(allStruFeatureHC,1));
for n = 1:size(allStruFeatureHC,1)
    
    g0struMat = squeeze(allStruFeatureHC(n,:,:));
    g0MSN = corr(g0struMat); 
    g0MSN(g0MSN==1) = 0;
    HCMSN{1,n}=g0MSN;
    fprintf('Subiect %d is done.\n', n);
end


PTMSN=cell(1,size(allStruFeaturePT,1)); 
for n = 1:size(allStruFeaturePT,1)

    g1struMat = squeeze(allStruFeaturePT(n,:,:));
    g1MSN = corr(g1struMat); 
    g1MSN(g1MSN==1) = 0;
    PTMSN{1,n}=g1MSN;
    fprintf('Subiect %d is done.\n', n);
end

allSubMSN = [HCMSN, PTMSN];

for subj=1:nsubs
    meanMS_regional(subj,:)=sum(allSubMSN{1,subj})./(nregs-1);
end

 
x1 = age;  
x2 = sex;  
x3 = eTIV;  
X = [ones(size(x1)) x1 x2 x3 x1.*x2 x1.*x3 x2.*x3 x1.*x2.*x3];  

% Calculate regional residuals:  
clear myresid_region  
for region=1:nregs  
    y = meanMS_regional(:,region);  
    [b,bint,resid]=regress(y,X);  
    YFIT = b(1) + b(2)*x1 + b(3)*x2 + b(4)*x3 + b(5)*x1.*x2 + b(6)*x1.*x3 + b(7)*x2.*x3 + b(8)*x1.*x2.*x3;  
    myresid_region(region,:)=y-YFIT;  
end  

 
cons=find(group==1);  
pats=find(group==2);  

% Calculate the average residual for each brain region. 
mean_resid_HC = zeros(nregs,1);  
mean_resid_PT = zeros(nregs,1);  
std_resid_HC = zeros(nregs,1);  
std_resid_PT = zeros(nregs,1);  

for region = 1:nregs  
    mean_resid_HC(region) = mean(myresid_region(region,cons));  
    mean_resid_PT(region) = mean(myresid_region(region,pats));  
    std_resid_HC(region) = std(myresid_region(region,cons));  
    std_resid_PT(region) = std(myresid_region(region,pats));  
end  

 
save('MSN_residuals.mat', 'mean_resid_HC', 'mean_resid_PT', 'std_resid_HC', 'std_resid_PT', 'myresid_region');  

x = reshape(myresid_region(:,cons),[nregs*length(cons),1]);  
y = reshape(myresid_region(:,pats),[nregs*length(pats),1]);  

figure  
h1 = histogram(x);  
hold on  
h2 = histogram(y);  
h1.Normalization = 'probability';  
h1.BinWidth = 0.01;  
h2.Normalization = 'probability';  
h2.BinWidth = 0.01;  
legend('Controls','Patients')  
xlim([-0.1 0.1])  
xlabel('MSN- regional residuals')  
ylabel('Relative frequency')  

 
figure('Position', [100 100 1200 400])  
bar([mean_resid_HC mean_resid_PT])  
hold on  
errorbar(1:nregs, mean_resid_HC, std_resid_HC, 'k.', 'LineWidth', 1)  
errorbar(1:nregs, mean_resid_PT, std_resid_PT, 'k.', 'LineWidth', 1)  
xlabel('Brain Regions')  
ylabel('Mean Residuals')  
title('Mean Residuals by Brain Region')  
legend('Controls', 'Patients')  
hold off 

%dummy=meanMS_regional;  
dummy = transpose(myresid_region);

clear mytstat mypval  
for region=1:nregs  
    tbl = table(age, sex, group, eTIV, dummy(:, region), 'VariableNames', {'age', 'sex', 'group', 'eTIV', 'Var4'});  
    tbl.sex = categorical(tbl.sex);  
    tbl.group = categorical(tbl.group);  
    lm = fitlm(tbl, 'Var4 ~ age*sex*eTIV + group');  
    mytstat(region)=lm.Coefficients{4,3};  
    mypval(region)=lm.Coefficients{4,4};  
end  

mytstat=transpose(mytstat);  
mypval=transpose(mypval);  
save('MSNtvalue.mat','mytstat','mypval');


alpha = 0.05;  
n = length(mypval);  
[sorted_pval, sort_idx] = sort(mypval);  
 
FDRadjusted_pval = zeros(size(mypval));  


for i = 1:n  
    FDRadjusted_pval(sort_idx(i)) = sorted_pval(i) * n / i;  
end  

for i = n-1:-1:1  
    FDRadjusted_pval(sort_idx(i)) = min(FDRadjusted_pval(sort_idx(i)), FDRadjusted_pval(sort_idx(i+1)));  
end  

FDRadjusted_pval = min(FDRadjusted_pval, 1);  

 
FDR_significant = FDRadjusted_pval <= alpha;  

save('MSNtvalue_FDR.mat', 'mytstat', 'mypval', 'FDRadjusted_pval', 'FDR_significant');  
 
fprintf('\nAnalysis Results:\n');  
fprintf('Number of significant regions (uncorrected p < 0.05): %d\n', sum(mypval < 0.05));  
fprintf('Number of significant regions (FDR corrected p < 0.05): %d\n', sum(FDR_significant));  
 
significant_regions = find(FDR_significant);  
fprintf('\nSignificant Regions after FDR correction:\n');  
for i = 1:length(significant_regions)  
    region = significant_regions(i);  
    fprintf('Region %d: t = %.4f, p = %.4e, FDR-p = %.4e\n', ...  
        region, mytstat(region), mypval(region), FDRadjusted_pval(region));  
    fprintf('Mean residual (Controls): %.4f ± %.4f\n', ...  
        mean_resid_HC(region), std_resid_HC(region));  
    fprintf('Mean residual (Patients): %.4f ± %.4f\n', ...  
        mean_resid_PT(region), std_resid_PT(region));  
    fprintf('-------------------\n');  
end  


