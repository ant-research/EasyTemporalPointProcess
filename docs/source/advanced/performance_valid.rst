=========================================
Performance validation of EasyTPP models
=========================================

We run the experiments on various dataset to validate the implementations: each model is trained with a max number of epochs and 
the best model is selected based on the performance on the valid set, then we report the results on the test set.


These are historical benchmark results, with model names updated to the
current IDs; they do not cover every model in version 0.4.0.

Simulated dataset
---------------------------
Conttime
**********************



+--------------+----------+----------+----------+--------------------+
| Models       | Loglike  | RMSE     | Acc      | Num Training Epochs|
+==============+==========+==========+==========+====================+
| NHP          | -0.93504 |  0.34000 | 0.38656  |        200         |
+--------------+----------+----------+----------+--------------------+
| AttNHP       | -1.02001 | 0.33678  | 0.36782  | 200                |
+--------------+----------+----------+----------+--------------------+
| AttNHP       | -1.00593 | 0.33685  | 0.37723  | 500                |
+--------------+----------+----------+----------+--------------------+
| THP          | -0.99827 | 0.33717  | 0.36498  | 500                |
+--------------+----------+----------+----------+--------------------+



Real dataset
------------

Taxi
****
