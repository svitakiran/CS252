'''linear_regression.py
Subclass of Analysis that performs linear regression on data
Svita Kiran
CS 252: Mathematical Data Analysis Visualization
Spring 2025
'''
import numpy as np
import scipy.linalg
import matplotlib.pyplot as plt

import analysis


class LinearRegression(analysis.Analysis):
    '''
    Perform and store linear regression and related analyses
    '''

    def __init__(self, data):
        '''

        Parameters:
        -----------
        data: Data object. Contains all data samples and variables in a dataset.
        '''
        super().__init__(data)

        # ind_vars: Python list of strings.
        #   1+ Independent variables (predictors) entered in the regression.
        self.ind_vars = None
        # dep_var: string. Dependent variable predicted by the regression.
        self.dep_var = None

        # A: ndarray. shape=(num_data_samps, num_ind_vars)
        #   Matrix for independent (predictor) variables in linear regression
        self.A = None

        # y: ndarray. shape=(num_data_samps, 1)
        #   Vector for dependent variable (true values) being predicted by linear regression
        self.y = None

        # R2: float. R^2 statistic
        self.R2 = None

        # Mean squared error (MSE). float. Measure of quality of fit
        self.mse = None

        # slope: ndarray. shape=(num_ind_vars, 1)
        #   Regression slope(s)
        self.slope = None
        # intercept: float. Regression intercept
        self.intercept = None
        # residuals: ndarray. shape=(num_data_samps, 1)
        #   Residuals from regression fit
        self.residuals = None

        # p: int. Polynomial degree of regression model (Week 2)
        self.p = 1

    def linear_regression(self, ind_vars, dep_var, method='scipy', p=1):
        '''Performs a linear regression on the independent (predictor) variable(s) `ind_vars`
        and dependent variable `dep_var` using the method `method`.

        Parameters:
        -----------
        ind_vars: Python list of strings. 1+ independent variables (predictors) entered in the regression.
            Variable names must match those used in the `self.data` object.
        dep_var: str. 1 dependent variable entered into the regression.
            Variable name must match one of those used in the `self.data` object.
        method: str. Method used to compute the linear regression. Here are the options:
            'scipy': Use scipy's lstsq function.
            'normal': Use normal equations.
            'qr': Use QR factorization

        TODO:
        - Use your data object to select the variable columns associated with the independent and
        dependent variable strings.
        - Perform linear regression using the appropriate method.
        - Compute R^2 on the fit and the residuals.
        - By the end of this method, all instance variables should be set (see constructor).

        NOTE: Use other methods in this class where ever possible (do not write the same code twice!)
        '''
        x = self.data[ind_vars].values
        y = self.data[dep_var].values
        x = np.c_[np.ones(x.shape[0]), x]

        if method == 'scipy':
            self.linear_regression_scipy(x, y)
        elif method == 'normal':
            self.linear_regression_normal(x, y)
        elif method == 'qr':
            self.linear_regression_qr(x, y)
        else:
            raise ValueError(f"Method '{method}' is not supported. Use 'scipy', 'normal', or 'qr'.")


    def linear_regression_scipy(self, A, y):
        '''Performs a linear regression using scipy's built-in least squares solver (scipy.linalg.lstsq).
        Solves the equation y = Ac for the coefficient vector c.

        Parameters:
        -----------
        A: ndarray. shape=(num_data_samps, num_ind_vars).
            Data matrix for independent variables.
        y: ndarray. shape=(num_data_samps, 1).
            Data column for dependent variable.

        Returns
        -----------
        c: ndarray. shape=(num_ind_vars+1, 1)
            Linear regression slope coefficients for each independent var PLUS the intercept term
        '''
        Aint = np.column_stack([np.ones(A.shape[0]), A])
        c, resids, rank, s = scipy.linalg.lstsq(Aint, y)
        
        self.coeffs = c
        self.slope = c[1:]
        self.intercept = c[0]
        self.residuals = y - np.dot(Aint, c)
        
        ss_total = np.sum((y - np.mean(y)) ** 2)
        ss_residual = np.sum(self.residuals ** 2)
        self.R2 = 1 - (ss_residual / ss_total)
        self.mse = np.mean(self.residuals ** 2)
        return c

    def linear_regression_normal(self, A, y):
        '''Performs a linear regression using the normal equations.
        Solves the equation y = Ac for the coefficient vector c.

        See notebook for a refresher on the equation

        Parameters:
        -----------
        A: ndarray. shape=(num_data_samps, num_ind_vars).
            Data matrix for independent variables.
        y: ndarray. shape=(num_data_samps, 1).
            Data column for dependent variable.

        Returns
        -----------
        c: ndarray. shape=(num_ind_vars+1, 1)
            Linear regression slope coefficients for each independent var AND the intercept term
        '''
        Aint = np.column_stack([np.ones(A.shape[0]), A])
        ATA = np.dot(Aint.T, Aint)
        ATy = np.dot(Aint.T, y)
        
        c = np.linalg.solve(ATA, ATy)
        
        self.slope = c[1:]
        self.intercept = c[0]
        self.residuals = y - np.dot(Aint, c)
        
        ss_total = np.sum((y - np.mean(y))**2)
        ss_residual = np.sum(self.residuals**2)
        self.R2 = 1 - (ss_residual / ss_total)
        self.mse = np.mean(self.residuals**2)
        
        return c

    def linear_regression_qr(self, A, y):
        '''Performs a linear regression using the QR decomposition

        (Week 2)

        See notebook for a refresher on the equation

        Parameters:
        -----------
        A: ndarray. shape=(num_data_samps, num_ind_vars).
            Data matrix for independent variables.
        y: ndarray. shape=(num_data_samps, 1).
            Data column for dependent variable.

        Returns
        -----------
        c: ndarray. shape=(num_ind_vars+1, 1)
            Linear regression slope coefficients for each independent var AND the intercept term

        NOTE: You should not compute any matrix inverses! Check out scipy.linalg.solve_triangular
        to backsubsitute to solve for the regression coefficients `c`.
        '''
        Q, R = self.qr_decomposition(A)

        QTy = Q.T @ y
        c = scipy.linalg.solve_triangular(R, QTy)

        return c

    def qr_decomposition(self, A):
        '''Performs a QR decomposition on the matrix A. Make column vectors orthogonal relative
        to each other. Uses the Gram–Schmidt algorithm

        (Week 2)

        Parameters:
        -----------
        A: ndarray. shape=(num_data_samps, num_ind_vars+1).
            Data matrix for independent variables.

        Returns:
        -----------
        Q: ndarray. shape=(num_data_samps, num_ind_vars+1)
            Orthonormal matrix (columns are orthogonal unit vectors — i.e. length = 1)
        R: ndarray. shape=(num_ind_vars+1, num_ind_vars+1)
            Upper triangular matrix

        TODO:
        - Q is found by the Gram–Schmidt orthogonalizing algorithm.
        Summary: Step thru columns of A left-to-right. You are making each newly visited column
        orthogonal to all the previous ones. You do this by projecting the current column onto each
        of the previous ones and subtracting each projection from the current column.
            - NOTE: Very important: Make sure that you make a COPY of your current column before
            subtracting (otherwise you might modify data in A!).
        Normalize each current column after orthogonalizing.
        - R is found by equation summarized in notebook
        '''
        num_data_samps, num_ind_vars = A.shape
        Q = np.zeros((num_data_samps, num_ind_vars))
        R = np.zeros((num_ind_vars, num_ind_vars))

        for j in range(num_ind_vars):
            q_j = A[:, j].copy()

            for i in range(j):
                R[i, j] = np.dot(Q[:, i].T, q_j)
                q_j -= R[i, j] * Q[:, i]
            R[j, j] = np.linalg.norm(q_j)
            Q[:, j] = q_j / R[j, j]
        return Q, R

    def predict(self, X=None):
        '''Use fitted linear regression model to predict the values of data matrix self.A.
        Generates the predictions y_pred = mA + b, where (m, b) are the model fit slope and intercept,
        A is the data matrix.

        Parameters:
        -----------
        X: ndarray. shape=(num_data_samps, num_ind_vars).
            If None, use self.A for the "x values" when making predictions.
            If not None, use X as independent var data as "x values" used in making predictions.

        Returns
        -----------
        y_pred: ndarray. shape=(num_data_samps, 1)
            Predicted y (dependent variable) values

        NOTE: You can write this method without any loops!
        '''
        if X is None:
            X = self.A

        Xint = np.column_stack([np.ones(X.shape[0]), X])
        pred = np.dot(Xint, np.concatenate(([self.intercept], self.slope)))

        return pred


    def r_squared(self, y_pred):
        '''Computes the R^2 quality of fit statistic

        Parameters:
        -----------
        y_pred: ndarray. shape=(num_data_samps,).
            Dependent variable values predicted by the linear regression model

        Returns:
        -----------
        R2: float.
            The R^2 statistic
        '''
        y_actual = self.y
        y_mean = np.mean(y_actual)

        ss_total = np.sum((y_actual - y_mean) ** 2)
        ss_residual = np.sum((y_actual - y_pred) ** 2)

        R2 = 1 - (ss_residual / ss_total)

        return R2


    def compute_residuals(self, y_pred):
        '''Determines the residual values from the linear regression model

        Parameters:
        -----------
        y_pred: ndarray. shape=(num_data_samps, 1).
            Data column for model predicted dependent variable values.

        Returns
        -----------
        residuals: ndarray. shape=(num_data_samps, 1)
            Difference between the y values and the ones predicted by the regression model at the
            data samples
        '''
        y_actual = self.y
        residuals = y_actual - y_pred

        return residuals


    def compute_mse(self):
        '''Computes the mean squared error in the predicted y compared the actual y values.
        See notebook for equation.

        Returns:
        -----------
        float. Mean squared error

        Hint: Make use of self.compute_residuals
        '''
        y_pred = self.predict()
        residuals = self.compute_residuals(y_pred)
        mse = np.mean(residuals ** 2)

        return mse


    def scatter(self, ind_var, dep_var, title):
        '''Creates a scatter plot with a regression line to visualize the model fit.
        Assumes linear regression has been already run.

        Parameters:
        -----------
        ind_var: string. Independent variable name
        dep_var: string. Dependent variable name
        title: string. Title for the plot

        TODO:
        - Use your scatter() in Analysis to handle the plotting of points. Note that it returns
        the (x, y) coordinates of the points.
        - Sample evenly spaced x values for the regression line between the min and max x data values
        - Use your regression slope, intercept, and x sample points to solve for the y values on the
        regression line.
        - Plot the line on top of the scatterplot.
        - Make sure that your plot has a title (with R^2 value in it)
        '''
        x, y = self.scatter(ind_var, dep_var)
    
        plt.scatter(x, y, label='Data Points')
        x_line = np.linspace(np.min(x), np.max(x), 100)
        y_line = self.slope * x_line + self.intercept

        plt.plot(x_line, y_line, color='red', label='Regression Line')

        R2 = self.r_squared(y)
        plt.title(f"{title} (R² = {R2:.4f})")
        plt.xlabel(ind_var)
        plt.ylabel(dep_var)
        plt.legend()
        plt.show()

    def pair_plot(self, data_vars, fig_sz=(12, 12), hists_on_diag=True):
        '''Makes a pair plot with regression lines in each panel.
        There should be a len(data_vars) x len(data_vars) grid of plots, show all variable pairs
        on x and y axes.

        Parameters:
        -----------
        data_vars: Python list of strings. Variable names in self.data to include in the pair plot.
        fig_sz: tuple. len(fig_sz)=2. Width and height of the whole pair plot figure.
            This is useful to change if your pair plot looks enormous or tiny in your notebook!
        hists_on_diag: bool. If true, draw a histogram of the variable along main diagonal of
            pairplot.

        TODO:
        - Use your pair_plot() in Analysis to take care of making the grid of scatter plots.
        Note that this method returns the figure and axes array that you will need to superimpose
        the regression lines on each subplot panel.
        - In each subpanel, plot a regression line of the ind and dep variable. Follow the approach
        that you used for self.scatter. Note that here you will need to fit a new regression for
        every ind and dep variable pair.
        - Make sure that each plot has a title (with R^2 value in it)
        '''
        pair_plot_figure = sns.pairplot(self.data, vars=data_vars, kind="scatter", diag_sharey=False, 
                                    plot_kws={'alpha':0.7}, height=fig_sz[0] / len(data_vars))
    
        for i, row_var in enumerate(data_vars):
            for j, col_var in enumerate(data_vars):
                ax = pair_plot_figure.axes[i, j]
                
                if i != j:
                    x = self.data[row_var].values
                    y = self.data[col_var].values

                    self.linear_regression([row_var], col_var, method='scipy')
                    y_pred = self.predict(x.reshape(-1, 1))
                    ax.plot(x, y_pred, color='red', label=f'Reg Line: R²={self.R2:.4f}')
                    ax.set_title(f'{row_var} vs {col_var} (R²={self.R2:.4f})')

                if i == j and hists_on_diag:
                    ax.hist(self.data[row_var], bins=20, color='gray', alpha=0.7)
        
        plt.tight_layout()
        plt.show()


    def make_polynomial_matrix(self, A, p):
        '''Takes an independent variable data column vector `A and transforms it into a matrix appropriate
        for a polynomial regression model of degree `p`.

        (Week 2)

        Parameters:
        -----------
        A: ndarray. shape=(num_data_samps, 1)
            Independent variable data column vector x
        p: int. Degree of polynomial regression model.

        Returns:
        -----------
        ndarray. shape=(num_data_samps, p)
            Independent variable data transformed for polynomial model.
            Example: if p=10, then the model should have terms in your regression model for
            x^1, x^2, ..., x^9, x^10.

        NOTE: There should not be a intercept term ("x^0"), the linear regression solver method
        will take care of that.
        '''
        A = A.reshape(-1, 1)

        poly_matrix = np.zeros((A.shape[0], p))

        for i in range(1, p + 1):
            poly_matrix[:, i - 1] = np.power(A.flatten(), i)

        return poly_matrix

    def poly_regression(self, ind_var, dep_var, p, method='normal'):
        '''Perform polynomial regression — generalizes self.linear_regression to polynomial curves
        (Week 2)
        NOTE: For single linear regression only (one independent variable only)

        Parameters:
        -----------
        ind_var: str. Independent variable entered in the single regression.
            Variable names must match those used in the `self.data` object.
        dep_var: str. Dependent variable entered into the regression.
            Variable name must match one of those used in the `self.data` object.
        p: int. Degree of polynomial regression model.
             Example: if p=10, then the model should have terms in your regression model for
             x^1, x^2, ..., x^9, x^10, and a column of homogeneous coordinates (1st).
        method: str. Least squares solver method to use.
            Supported options: 'normal', 'scipy', 'qr' (to be added later)

        TODO:
        - This method should mirror the structure of self.linear_regression (compute all the same things)
        - Differences are:
            - You create a matrix based on the independent variable data matrix (self.A) with columns
            appropriate for polynomial regresssion. Do this with self.make_polynomial_matrix.
            - You set the instance variable for the polynomial regression degree (self.p)
        '''
        A = self.data[ind_var].values
        y = self.data[dep_var].values

        X = self.make_polynomial_matrix(A, p)

        if method == 'normal':
            XtX_inv = np.linalg.inv(X.T @ X)
            self.coefficients = XtX_inv @ (X.T @ y)
        elif method == 'scipy':
            self.coefficients, _, _, _ = scipy.linalg.lstsq(X, y)
        elif method == 'qr':
            Q, R = np.linalg.qr(X)
            self.coefficients = np.linalg.solve(R, Q.T @ y)
        else:
            raise ValueError("Method not recognized. Use 'normal', 'scipy', or 'qr'.")

        self.intercept = self.coefficients[0]
        self.coefficients = self.coefficients[1:]

        y_hat = X @ np.append(self.intercept, self.coefficients)

        ss_total = np.sum((y - np.mean(y)) ** 2)
        ss_residual = np.sum((y - y_hat) ** 2)
        self.r_squared = 1 - (ss_residual / ss_total)

        self.residuals = y - y_hat

        self.p = p

    def get_fitted_slope(self):
        '''Returns the fitted regression slope.
        (Week 2)

        Returns:
        -----------
        ndarray. shape=(num_ind_vars, 1). The fitted regression slope(s).
        '''
        if self.coefficients is None:
            raise ValueError("The regression model has not been fitted yet.")
        
        return self.coefficients.reshape(-1, 1)


    def get_fitted_intercept(self):
        '''Returns the fitted regression intercept.
        (Week 2)

        Returns:
        -----------
        float. The fitted regression intercept(s).
        '''
        if self.coefficients is None:
            raise ValueError("The regression model has not been fitted yet.")
        
        return float(self.intercept)


    def initialize(self, ind_vars, dep_var, slope, intercept, p):
        '''Sets fields based on parameter values.
        (Week 2)

        Parameters:
        -----------
        ind_vars: Python list of strings. 1+ independent variables (predictors) entered in the regression.
            Variable names must match those used in the `self.data` object.
        dep_var: str. Dependent variable entered into the regression.
            Variable name must match one of those used in the `self.data` object.
        slope: ndarray. shape=(num_ind_vars, 1)
            Slope coefficients for the linear regression fits for each independent var
        intercept: float.
            Intercept for the linear regression fit
        p: int. Degree of polynomial regression model.

        TODO:
        - Use parameters and call methods to set all instance variables defined in constructor.
        '''
        self.ind_vars = ind_vars
        self.dep_var = dep_var
        self.coefficients = slope
        self.intercept = intercept
        self.p = p
