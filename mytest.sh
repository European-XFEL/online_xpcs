pip uninstall -y online_xpcs
pip install .
#pytest tests/test_352_litframes.py
cd examples
python3 multi_module_data.py

cd ../tests
bash run_tests_local.sh

