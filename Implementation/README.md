Dataset for prediction model
Cinebench R23 CPU dataset CPU single-core and multi-core 2
Blender Open Data CPU rendering and GPU rendering 2
Geekbench GPU 2022 GPU compute performance 1
PassMark RAM dataset Latency, read and write 3
PassMark SSD/HDD dataset SSD and HDD Disk Mark 2
-> now, diffrerent 10 model can predict different parts, some model is duplicated at some points, but prepared for covering each other's unstable points
(they are trained by different data, but architecture is same)

these covers RAM, SSD, GPU and CPU and so on.
blender just covered GPU and CPU, but it doesn't seem enough to evaluate entire pc performance. that's why I add another components datasets. 
separate model by datasets(pc components)

what is still missing
-> how to sum up to each components evaluation score? -> now, system just put them together, but it is fine or not?
-> sometimes the prediction for unknown pc components is not accuracy. 
-> I still don't prepare exploration model(fetch pc components and combine them and then try to find new combination) and recommendation system. 


model architecture
transformer -> catboost
checked their performance and catboost outperform transformer so, choose catboost and catboost is good at recoginizing relationship numerical value and categorical features.

API
・SerpAPI -> for scraping pc parts data(scraping can allow system to get dynamic latest data)
・prediction model API(it will display score as output and it will require each components numerical and categorical data which isconverted in feature_category.py)


