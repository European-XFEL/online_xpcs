

from online_xpcs.online_xpcs.cpp_kernels import doXPCS_onlinemid, hello_world_cython

def package_hello_world():
    print("python package:  hello wooorld from pythin")
    hello_world_cython()