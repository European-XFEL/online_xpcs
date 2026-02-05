from Cython.Build import cythonize
import numpy

from setuptools import setup, find_packages, Extension

cpp_compile_args = ['-std=c++20', '-O3', 
                    '-finline-functions',
                    '-m64','-funroll-loops',
                    '-march=native']

extensions = [Extension('online_xpcs.online_xpcs.cpp_kernels', 
                        ['src/online_xpcs/cpp/xpcs_cpp.pyx', 'src/online_xpcs/cpp/xpcs_impl.cpp'],
                        include_dirs=['src/online_xpcs/cpp',numpy.get_include()], 
                        language='c++',
                        extra_compile_args=cpp_compile_args)]

setup(
    name="online_xpcs",
    version="1.0.0",
    author="Mads Jakobsen",
    author_email="mads.jakobsen@xfel.eu",
    ext_modules=cythonize(extensions, language_level = "3"),
    package_dir={"": "src"},
    packages=find_packages("src"),
    #install_requires=['numpy', 'Cython']
)
