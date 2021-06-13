import numpy as np
def decompose(rates, period=12):
    n=len(rates)
    trend=np.convolve(rates,np.ones(period)/period,mode='valid')
    seasonal=np.zeros(period)
    for i in range(period):
        vals=[rates[j] for j in range(i,n,period)]
        seasonal[i]=np.mean(vals)-np.mean(rates)
    residual=rates[period//2:period//2+len(trend)]-trend-np.tile(seasonal,len(trend)//period+1)[:len(trend)]
    return trend,seasonal,residual[:len(trend)]
def forecast(rates, horizon=6, period=12):
    trend,seasonal,_=decompose(rates,period)
    slope=np.polyfit(range(len(trend)),trend,1)[0]
    last_trend=trend[-1]
    fc=[]
    for h in range(1,horizon+1):
        t=last_trend+slope*h
        s=seasonal[(len(rates)+h)%period]
        fc.append(round(t+s,0))
    return fc
if __name__=="__main__":
    np.random.seed(42)
    base=np.linspace(2000,3500,36)+np.sin(np.linspace(0,6*np.pi,36))*400+np.random.normal(0,100,36)
    print("Forecast (6mo):",forecast(base))
