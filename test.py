import numpy as np



def generate_test_data():

    # generate test xpcs data of the shape 
    time_dim = 350
    slow_scan_dim = 256
    fast_scan_dim = 256
    dims = (time_dim, slow_scan_dim, fast_scan_dim)

    data = np.zeros(shape=dims)
    
    return data

def hello_world():
    print("hello world!")

if __name__ == '__main__':
    hello_world()
