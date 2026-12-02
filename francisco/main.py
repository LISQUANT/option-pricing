import numpy as np
from scipy.stats import norm
import math
print("Please imput values for the following metrics:")
option_type= str(input("type of option, call or put: "))
risk_free_rate=float(input("drift: "))
volatility= float(input("volatility: "))
days=int(input("days till expiration: "))
stock_price=float(input("stock price: "))
strike_price=float(input("strike price: "))
deltaT= days/365
def black_scholes(s0,K,T,r,sigma,option_type):
    d1=(np.log(s0/K)+(r+0.5*sigma**2)*T)/(sigma*np.sqrt(T))
    d2=d1-sigma*np.sqrt(T)
    if option_type=="call":
        price=s0*norm.cdf(d1)-K*np.exp(-r*T)*norm.cdf(d2)
    elif option_type=="put":
        price=K*np.exp(-r*T)*norm.cdf(-d2)-s0*norm.cdf(-d1)
    return price*100
def monte_carlo_european_pricing(s0,K,mu,sigma,deltaT,option_type):
    count=100000
    yi=np.random.normal(size=count)
    stock_var=(mu-((sigma**2)/2))*deltaT
    weiner_process=sigma*yi*np.sqrt(deltaT)
    stock_hist=s0*(np.exp(stock_var+weiner_process))
    if(option_type=="call"):
        payoff= np.maximum(stock_hist-K,0)
    elif(option_type=="put"):
        payoff= np.maximum(K-stock_hist,0)
    expected_value=payoff.mean()
    discount_value=np.exp(-mu*deltaT)
    return discount_value*expected_value*100
def monte_carlo_vector(s0,K,mu,sigma,deltaT,dt=1/365):
    n_step=int(round(deltaT/dt))
    time_vector=np.linspace(0,deltaT,num=n_step+1)
    stock_var=(mu-(sigma**2/2))*time_vector
    w=np.zeros(n_step+1)
    for i in range(1,n_step+1):
        yi=np.random.normal()
        w[i]=w[i-1]+(yi*np.sqrt(dt))
    weiner_process=sigma*w
    s=s0*(np.exp(stock_var+weiner_process))
    return s
def monte_carlo_american(s0,K,mu,sigma,deltaT,option_type,dt=1/365):
    count=10000
    n_step=int(round(deltaT/dt))
    full_history=np.zeros((count,n_step+1))
    for i in range(count):
        full_history[i]=monte_carlo_vector(s0,K,mu,sigma,deltaT)
    if(option_type=="call"):
        cash_flow=np.maximum(full_history[:,-1]-K,0)
    elif(option_type=="put"):
        cash_flow=np.maximum(K-full_history[:,-1],0)
    for j in range(n_step-1,0,-1):
        cash_flow=cash_flow*np.exp(-mu*dt)
        X=[]
        Y=[]
        if(option_type=="call"):
            for i in range(count):
                if(full_history[i][j]>K):
                    X.append(full_history[i][j])
                    Y.append(cash_flow[i])
            coeffs=np.polyfit(X,Y,deg=3)
            for i in range(count):
                if(len(X)>5):
                    if(full_history[i][j]>K):
                        if(full_history[i][j]-K>np.polyval(coeffs, full_history[i][j])):
                            cash_flow[i]=full_history[i][j]-K
        elif(option_type=="put"):
            for i in range(count):
                if(full_history[i][j]<K):
                    X.append(full_history[i][j])
                    Y.append(cash_flow[i])
            coeffs=np.polyfit(X,Y,deg=3)
            for i in range(count):
                if(len(X)>5):
                    if(full_history[i][j]<K):
                        if(K-full_history[i][j]>np.polyval(coeffs, full_history[i][j])):
                            cash_flow[i]=K-full_history[i][j]
    cash_flow=cash_flow*np.exp(-mu*dt)
    return cash_flow.mean()*100
def monte_carlo_asian(s0,K,mu,sigma,deltaT,option_type,dt=1/365):
    count=10000
    S_bar=np.zeros(count)
    for i in range(count):
        S_bar[i]=monte_carlo_vector(s0=s0,K=K,mu=mu,sigma=sigma,deltaT=deltaT,dt=dt).mean()
    if(option_type=="call"):
        payoff_asian=np.maximum(S_bar-K,0)
    elif(option_type=="put"):
        payoff_asian=np.maximum(K-S_bar,0)
    return payoff_asian.mean()*np.exp(-mu*deltaT)*100
def binomial_tree_european_pricing(s0,K,deltaT,volatility,mu,option_type):
    step_count=10000
    dt=deltaT/step_count
    up_factor=math.exp(volatility*math.sqrt(dt))
    down_factor=1/up_factor
    risk_neutral_prob=(math.exp(mu*dt)-down_factor)/(up_factor-down_factor)
    j=np.arange(step_count+1)
    stock_tree=s0*(up_factor**j)*(down_factor**(step_count-j))
    if(option_type=="call"):    
        pay=np.maximum(stock_tree-K,0)
    elif(option_type=="put"):
        pay=np.maximum(K-stock_tree,0)
    for i in range(step_count-1,-1,-1):
        pay[:i+1]=np.exp(-mu*dt)*(risk_neutral_prob*pay[1:i+2]+(1-risk_neutral_prob)*pay[:i+1])
    return pay[0]*100
def binomial_tree_american_pricing(s0,K,deltaT,volatility,mu,option_type):
    step_count=100
    dt=deltaT/step_count
    up_factor=math.exp(volatility*math.sqrt(dt))
    down_factor=1/up_factor
    risk_neutral_prob=(math.exp(mu*dt)-down_factor)/(up_factor-down_factor)
    stock_tree=np.ones((step_count+1,step_count+1))
    for i in range(step_count+1):
        for j in range(step_count+1):
            stock_tree[i][j]=s0*(up_factor**j)*down_factor**(i-j)
    value=np.zeros((step_count+1,step_count+1))
    if(option_type=="call"):
        value[step_count,:]=np.maximum(stock_tree[step_count,:]-K,0)
        for i in range(step_count-1,-1,-1):
            for j in range(i,-1,-1):
                value[i][j]=max(max(stock_tree[i][j]-K,0),np.exp(-mu*dt)*(risk_neutral_prob*value[i+1][j+1]+(1-risk_neutral_prob)*value[i+1][j]))
    elif(option_type=="put"):
        value[step_count,:]=np.maximum(K-stock_tree[step_count,:],0)
        for i in range(step_count-1,-1,-1):
            for j in range(i,-1,-1):
                value[i][j]=max(max(K-stock_tree[i][j],0),np.exp(-mu*dt)*(risk_neutral_prob*value[i+1][j+1]+(1-risk_neutral_prob)*value[i+1][j]))
    return value[0][0]*100
print("European option value based on:\n -Monte Carlo-",monte_carlo_european_pricing(s0=stock_price,K=strike_price,mu=risk_free_rate,sigma=volatility,deltaT=deltaT,option_type=option_type),"\n -Binomial Tree-", binomial_tree_european_pricing(stock_price,strike_price,deltaT,volatility,risk_free_rate,option_type),"\n -Black-Scholes-", black_scholes(stock_price,strike_price,deltaT,risk_free_rate,volatility,option_type))
print("\nAmerican option value based on:\n -Monte Carlo-",monte_carlo_american(stock_price,strike_price,risk_free_rate,volatility,deltaT,option_type),"\n -Binomial Tree-",binomial_tree_american_pricing(stock_price,strike_price,deltaT,volatility,risk_free_rate,option_type))
print("\n Asian option value based on:\n -Monte Carlo-",monte_carlo_asian(stock_price,strike_price,risk_free_rate,volatility,deltaT,option_type))
def delta(s0,K,mu,sigma,deltaT,option_type,dt=1/365):
    e=0.01*s0
    delt=np.zeros(6)
    np.random.seed(30)
    up_euro=monte_carlo_european_pricing(s0+e,K,mu,sigma,deltaT,option_type)
    np.random.seed(30)
    down_euro=monte_carlo_european_pricing(s0-e,K,mu,sigma,deltaT,option_type)
    delt[0]=(up_euro-down_euro)/(2*e)
    delt[1]=(binomial_tree_european_pricing(s0+e,K,deltaT,volatility,mu,option_type)-binomial_tree_european_pricing(s0-e,K,deltaT,volatility,mu,option_type))/(2*e)
    delt[2]=(black_scholes(s0+e,K,deltaT,mu,sigma,option_type)-black_scholes(s0-e,K,deltaT,mu,sigma,option_type))/(2*e)
    np.random.seed(30)
    up_american=monte_carlo_american(s0+e,K,mu,sigma,deltaT,option_type,dt=1/365)
    np.random.seed(30)
    down_american=monte_carlo_american(s0-e,K,mu,sigma,deltaT,option_type,dt=1/365)
    delt[3]=(up_american-down_american)/(2*e)
    delt[4]=(binomial_tree_american_pricing(s0+e,K,deltaT,volatility,mu,option_type)-binomial_tree_american_pricing(s0-e,K,deltaT,volatility,mu,option_type))/(2*e)
    np.random.seed(30)
    up_asian=monte_carlo_asian(s0+e,K,mu,sigma,deltaT,option_type,dt=1/365)
    np.random.seed(30)
    down_asian=monte_carlo_asian(s0-e,K,mu,sigma,deltaT,option_type,dt=1/365)
    delt[5]=(up_asian-down_asian)/(2*e)
    return delt
def gamma(s0,K,mu,sigma,deltaT,option_type,dt=1/365):
    e=0.01*s0
    e1=0.05*s0
    gam=np.zeros(6)
    np.random.seed(30)
    up_euro=monte_carlo_european_pricing(s0+e,K,mu,sigma,deltaT,option_type)
    np.random.seed(30)
    down_euro=monte_carlo_european_pricing(s0-e,K,mu,sigma,deltaT,option_type)
    np.random.seed(30)
    gam[0]=(up_euro-2* monte_carlo_european_pricing(s0,K,mu,sigma,deltaT,option_type)+down_euro)/(e**2)
    gam[1]=(binomial_tree_european_pricing(s0+e1,K,deltaT,volatility,mu,option_type)-2*binomial_tree_european_pricing(s0,K,deltaT,volatility,mu,option_type)+binomial_tree_european_pricing(s0-e1,K,deltaT,volatility,mu,option_type))/(e1**2)
    gam[2]=(black_scholes(s0+e,K,deltaT,mu,sigma,option_type)-2*black_scholes(s0,K,deltaT,mu,sigma,option_type)+black_scholes(s0-e,K,deltaT,mu,sigma,option_type))/(e**2)
    np.random.seed(30)
    up_american=monte_carlo_american(s0+e,K,mu,sigma,deltaT,option_type,dt=1/365)
    np.random.seed(30)
    down_american=monte_carlo_american(s0-e,K,mu,sigma,deltaT,option_type,dt=1/365)
    np.random.seed(30)
    gam[3]=(up_american-2*monte_carlo_american(s0,K,mu,sigma,deltaT,option_type,dt=1/365)+down_american)/(e**2)
    gam[4]=(binomial_tree_american_pricing(s0+e1,K,deltaT,volatility,mu,option_type)-2*binomial_tree_american_pricing(s0,K,deltaT,volatility,mu,option_type)+binomial_tree_american_pricing(s0-e1,K,deltaT,volatility,mu,option_type))/(e1**2)
    np.random.seed(30)
    up_asian=monte_carlo_asian(s0+e,K,mu,sigma,deltaT,option_type,dt=1/365)
    np.random.seed(30)
    down_asian=monte_carlo_asian(s0-e,K,mu,sigma,deltaT,option_type,dt=1/365)
    np.random.seed(30)
    gam[5]=(up_asian-2*monte_carlo_asian(s0,K,mu,sigma,deltaT,option_type,dt=1/365)+down_asian)/(e**2)
    return gam
def vega(s0,K,mu,sigma,deltaT,option_type,dt=1/365):
    e=0.01*sigma
    veg=np.zeros(6)
    np.random.seed(30)
    up_euro=monte_carlo_european_pricing(s0,K,mu,sigma+e,deltaT,option_type)
    np.random.seed(30)
    down_euro=monte_carlo_european_pricing(s0,K,mu,sigma-e,deltaT,option_type)
    veg[0]=(up_euro-down_euro)/(2*e)
    veg[1]=(binomial_tree_european_pricing(s0,K,deltaT,sigma+e,mu,option_type)-binomial_tree_european_pricing(s0,K,deltaT,sigma-e,mu,option_type))/(2*e)
    veg[2]=(black_scholes(s0,K,deltaT,mu,sigma+e,option_type)-black_scholes(s0,K,deltaT,mu,sigma-e,option_type))/(2*e)
    np.random.seed(30)
    up_american=monte_carlo_american(s0,K,mu,sigma+e,deltaT,option_type,dt=1/365)
    np.random.seed(30)
    down_american=monte_carlo_american(s0,K,mu,sigma-e,deltaT,option_type,dt=1/365)
    veg[3]=(up_american-down_american)/(2*e)
    veg[4]=(binomial_tree_american_pricing(s0,K,deltaT,volatility+e,mu,option_type)-binomial_tree_american_pricing(s0,K,deltaT,volatility-e,mu,option_type))/(2*e)
    np.random.seed(30)
    up_asian=monte_carlo_asian(s0,K,mu,sigma+e,deltaT,option_type,dt=1/365)
    np.random.seed(30)
    down_asian=monte_carlo_asian(s0,K,mu,sigma-e,deltaT,option_type,dt=1/365)
    veg[5]=(up_asian-down_asian)/(2*e)
    return veg
def theta(s0,K,mu,sigma,deltaT,option_type,dt=1/365):
    e=1/52
    the=np.zeros(6)
    np.random.seed(30)
    down_euro=monte_carlo_european_pricing(s0,K,mu,sigma,deltaT-e,option_type)
    np.random.seed(30)
    the[0]=(down_euro-monte_carlo_european_pricing(s0,K,mu,sigma,deltaT,option_type))/(e)
    the[1]=(binomial_tree_european_pricing(s0,K,deltaT-e,volatility,mu,option_type)-binomial_tree_european_pricing(s0,K,deltaT,volatility,mu,option_type))/(e)
    the[2]=(black_scholes(s0,K,deltaT-e,mu,sigma,option_type)-black_scholes(s0,K,deltaT,mu,sigma,option_type))/(e)
    np.random.seed(30)
    down_american=monte_carlo_american(s0,K,mu,sigma,deltaT-e,option_type,dt=1/365)
    np.random.seed(30)
    the[3]=(down_american-monte_carlo_american(s0,K,mu,sigma,deltaT,option_type,dt=1/365))/(e)
    the[4]=(binomial_tree_american_pricing(s0,K,deltaT-e,volatility,mu,option_type)-binomial_tree_american_pricing(s0,K,deltaT,volatility,mu,option_type))/(e)
    np.random.seed(30)
    down_asian=monte_carlo_asian(s0,K,mu,sigma,deltaT-e,option_type,dt=1/365)
    np.random.seed(30)
    the[5]=(down_asian-monte_carlo_asian(s0,K,mu,sigma,deltaT,option_type,dt=1/365))/(e)
    return the
def rho(s0,K,mu,sigma,deltaT,option_type,dt=1/365):
    e=0.01
    rh=np.zeros(6)
    np.random.seed(30)
    up_euro=monte_carlo_european_pricing(s0,K,mu+e,sigma,deltaT,option_type)
    np.random.seed(30)
    down_euro=monte_carlo_european_pricing(s0,K,mu-e,sigma,deltaT,option_type)
    rh[0]=(up_euro-down_euro)/(2*e)
    rh[1]=(binomial_tree_european_pricing(s0,K,deltaT,volatility,mu+e,option_type)-binomial_tree_european_pricing(s0,K,deltaT,volatility,mu-e,option_type))/(2*e)
    rh[2]=(black_scholes(s0,K,deltaT,mu+e,sigma,option_type)-black_scholes(s0,K,deltaT,mu-e,sigma,option_type))/(2*e)
    np.random.seed(30)
    up_american=monte_carlo_american(s0,K,mu+e,sigma,deltaT,option_type,dt=1/365)
    np.random.seed(30)
    down_american=monte_carlo_american(s0,K,mu-e,sigma,deltaT,option_type,dt=1/365)
    rh[3]=(up_american-down_american)/(2*e)
    rh[4]=(binomial_tree_american_pricing(s0,K,deltaT,volatility,mu+e,option_type)-binomial_tree_american_pricing(s0,K,deltaT,volatility,mu-e,option_type))/(2*e)
    np.random.seed(30)
    up_asian=monte_carlo_asian(s0,K,mu+e,sigma,deltaT,option_type,dt=1/365)
    np.random.seed(30)
    down_asian=monte_carlo_asian(s0,K,mu-e,sigma,deltaT,option_type,dt=1/365)
    rh[5]=(up_asian-down_asian)/(2*e)
    return rh
print("Values of the greeks for all pricing ordered by (European Monte Carlo/Binomial Tree/Black Scholes, American Monte Carlo/Binomial Tree and Asian Monte Carlo:\n Delta-",delta(stock_price,strike_price,risk_free_rate,volatility,deltaT,option_type))
print("\n Gamma-", gamma(stock_price,strike_price,risk_free_rate,volatility,deltaT,option_type))
print("\n Vega-",vega(stock_price,strike_price,risk_free_rate,volatility,deltaT,option_type))
print("\n Theta-",theta(stock_price,strike_price,risk_free_rate,volatility,deltaT,option_type))
print("\n Rho-",rho(stock_price,strike_price,risk_free_rate,volatility,deltaT,option_type))