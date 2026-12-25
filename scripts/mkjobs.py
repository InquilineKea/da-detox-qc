import sys
from species import S
names = sys.argv[1:] or [n for n in S if n != 'PM_zw']
for n in names:
    for xc, b, s in [('pbe0-d3bj','def2-svpd','gas'), ('pbe0-d3bj','def2-svpd','smd'), ('pbe0-d3bj','def2-tzvpd','gas'), ('wb97x-d3bj','def2-tzvpd','gas')]:
        print(n, xc, b, s)
