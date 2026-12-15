This is a python package that contains the analysis code used at the MID instrument at the European XFEL to perform xpcs analysis in real time.

install via

```
pip install .
```


a minimal example and an example that essentially is the analysis procedure at MID can be found in 
```
'/examples/minimal_example.py'
'/examples/multi_module_data.py'
```

the output of an analysis gives a python dictionary with the following keys:

```
'ttc'
'ttc_off'
'ttc_on_minus_off'
'g2'
'g2_first_half'
'g2_second_half'
'g2_off'
'g2_off_first_half'
'g2_off_second_half'
'photon_histogram_per_bin_per_bunch'
'photon_histogram_per_bin'
'photon_count_per_bin_per_bunch'
'photons_histogram_0_to_9'
'total_num_photons_above_9'
'total_num_photons'
'count_pixel_ignored_due_to_above_threshold'
'count_pixel_ignored_due_to_below_threshold'
'count_pixel_ignored_due_to_nans'
'number_of_pixel_per_bin'
'number_of_pixel_total'
'kbar_total'
'kbar_per_bin'
'kbar_per_bin_per_bunch'
'photon_probability_total'
'photon_probability_per_bin'
'photon_probability_per_bin_per_bunch'
```
