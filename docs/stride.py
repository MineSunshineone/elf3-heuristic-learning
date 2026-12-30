"""ELF3 steady forward stride sketch. Kinematics only, for plotting, 0 < v <= 0.8."""
from math import *

def f(t,v):
    h=min(1,max(0,v/(3.674*.1335)-1))
    w=pi/(.28-.018*(v+h))
    c,s=cos(w*t),sin(w*t)
    a=v*(.28*(.1817*c+.0302*s)+.035*(1+min(1,v/(3.674*.1335)))*s)
    q=[-.1*v,0,a]
    for i in 1,-1:
        x=.0122256-.15*v*(1-.036*h/.28)*i*(.31*s-c)
        y=i*(.0025-.012*h)-.801/pi*3.674**2*s/(3.674**2+w*w)
        z=.6120768-(.05+.012*h)*max(0,i*s)**2
        j=i*.075
        X,Y=x*cos(j)+y*sin(j),y*cos(j)-x*sin(j)
        k=2*acos(min(1,hypot(X,Y,z)/.64))
        r,p=atan2(Y,z),-atan2(X,hypot(Y,z))-k/2
        C,S,U,V=cos(j-a),sin(j-a),cos(p+k),sin(p+k)
        q+=[atan2(-C*V-S*sin(r)*U,cos(r)*U),asin(S*V-C*sin(r)*U),
            atan2(S*U+C*sin(r)*V,C*cos(r)),k,p,r]
    for i in 1,-1:
        q+=[.106+i*v*(.0433*s-.1443*c),i*.26,-i*.2,
            .99+i*v*(.0142*s-.0997*c),.004,i*.082,i*.108]
    return q+[0,0]
