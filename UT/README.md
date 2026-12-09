The source code lambdagen.C produces Lambdas at the origin and points them toward the center of the ZDC, taking into account the 25 mrad crossing angle. It has two modes, either to produce Lambdas spherically symmetric (flat phi distribution) and with a flat theta distribution relative to the center. Alternatively a square distribution in px and py is created to cover the whole area of the ZDC.

To run just perform (within the eic-shell):

root -l -b -q lambdagen.C\(#number of events,[0,1],Run#\)

where 0 corresponds to the polar distribution and 1 to the square distribution.
The output file is currently written as HEPMC3 textfile to lambda_single_[polar,square]_{#events}Ev_Run{Run#}.hepmc3.tree.root

Several figures are produced as diagnostics which correspond to the momentum slices in px,pz and px,py in either the hadron beam direction (orig) or the ePIC Lab coordinates (rot). Also a projection of the Lambda to the ZDC plane at 35500 mm is plotted.  

The root file can be directly used in ddsim scripts via --inputFiles {hepmc3.tree.root filename}. 
