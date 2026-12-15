pip uninstall -y online_xpcs
pip install .
#pytest tests/test_352_litframes.py
cd examples

echo "----------------------------------"
echo "----------------------------------"
echo "RUNNING MULTI MODULE DATA EXAMPLE"
echo "----------------------------------"
echo "----------------------------------"

python3 multi_module_data.py

echo "----------------------------------"
echo "----------------------------------"
echo "RUNNING SINGLE MODULE DATA EXAMPLE"
echo "----------------------------------"
echo "----------------------------------"

python3 minimal_example.py

echo "----------------------------------"
echo "----------------------------------"
echo "RUNNING TESTS                     "
echo "----------------------------------"
echo "----------------------------------"

cd ../tests
bash run_tests_local.sh

