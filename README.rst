probsamplers
============

Draw samples and check probability densities in Python. The examples build
on Chi Feng's `mcmc-demo <https://github.com/chi-feng/mcmc-demo>`__ and
the `AM207 course material <https://github.com/Paul-Yuchao-Dong/am207>`__.

Install and test
----------------

From the project root, use a virtual environment with Python 3.11 or
later. For an editable install, replace the dot with ``-e .``.

.. code:: bash

   python -m pip install . pytest
   python -m pytest -q

Check a normal distribution
---------------------------

Draw a point, then evaluate the log density at a fixed position. The
sample varies. Its shape and the gradient at the fixed point do not.

.. code:: python

   import numpy as np
   from probsamplers.distributions.mvn import MultivariateNormal

   normal = MultivariateNormal(np.zeros(2), np.eye(2))
   assert normal.getSample().shape == (2,)
   x = np.array([2.0, 0.0])
   print(normal.logDensity(x))
   print(normal.gradLogDensity(x))

Expect about -3.837877 and the vector ``[-2., 0.]``. The gradient points
towards the origin. The
`quickstart <https://scimap.rgoswami.me/guides/probsamplers>`__ checks a
correlated distribution against SciPy. The `release
notes <https://github.com/HaoZeke/probsamplers/blob/main/CHANGELOG.org>`__
describe the correction in 0.1.3.
