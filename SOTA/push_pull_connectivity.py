"""
Afferent-RF correlation based connectivity consistent with GaborArborization.

GaborArborization builds each afferent RF as gabor(..., LGNAfferentOrientation + pi/2, ...),
i.e. the carrier varies perpendicular to the preferred orientation. Mozaik's
V1CorrelationBasedConnectivity evaluates the analytic RF correlation with the bare
LGNAfferentOrientation, which rotates each RF by 90 degrees around its own centre and gives
a wrong correlation whenever the two RF centres differ. The class below applies the same
pi/2 as GaborArborization; everything else is inherited unchanged.
"""
import numpy
from numpy import pi
from mozaik.connectors.vision import V1CorrelationBasedConnectivity
from mozaik.tools.misc import normal_function


class V1CorrelationBasedConnectivityCorrected(V1CorrelationBasedConnectivity):
    """
    V1CorrelationBasedConnectivity with the RF correlation computed for the RFs actually
    built by GaborArborization (orientation + pi/2 for source and target). Same parameters.
    """

    def evaluate(self,index,**params):

        target_or = self.target.get_neuron_annotation(index, 'LGNAfferentOrientation')
        target_phase = self.target.get_neuron_annotation(index, 'LGNAfferentPhase')
        target_ar = self.target.get_neuron_annotation(index, 'LGNAfferentAspectRatio')
        target_freq = self.target.get_neuron_annotation(index, 'LGNAfferentFrequency')
        target_size = self.target.get_neuron_annotation(index, 'LGNAfferentSize')
        target_posx = self.target.get_neuron_annotation(index, 'LGNAfferentX')
        target_posy = self.target.get_neuron_annotation(index, 'LGNAfferentY')

        assert numpy.all(self.source_or >= 0) and numpy.all(self.source_or <= pi)
        assert numpy.all(target_or >= 0) and numpy.all(target_or <= pi)
        assert numpy.all(self.source_phase >= 0) and numpy.all(self.source_phase <= 2*pi)
        assert numpy.all(target_phase >= 0) and numpy.all(target_phase <= 2*pi)

        corr = V1CorrelationBasedConnectivity.gabor_correlation_rescaled_parammeters(self.source_size,self.source_posx,self.source_posy,self.source_ar,self.source_or+pi/2,self.source_freq,self.source_phase,
                                                                                     target_size,target_posx,target_posy,target_ar,target_or+pi/2,target_freq,target_phase)

        assert numpy.all(corr >= -1.0) and numpy.all(corr <= 1.000001), ("The correlation is %f %f" % (numpy.min(corr),numpy.max(corr)))

        if self.parameters.target_synapses == 'excitatory':
            corr_gauss = normal_function(corr,mean=1,sigma=self.parameters.sigma)
        else:
            corr_gauss = normal_function(corr,mean=-1,sigma=self.parameters.sigma)

        return corr_gauss
