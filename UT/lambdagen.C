#include "HepMC3/GenEvent.h"
#include "HepMC3/GenParticle.h"
#include "HepMC3/GenVertex.h"
#include "HepMC3/WriterAscii.h"
#include "HepMC3/WriterRootTree.h"
#include "HepMC3/FourVector.h"

#include <cmath>
#include <iostream>
#include <memory>
#include <random>

TH2F *ldist_pxpz2;
TH2F *ldist_pxpz;
TH2F *ldist_pxpy2;
TH2F *ldist_pxpy;

TH2F *ldist_zdc;
int lambdagen(const int N_EVENTS = 10000, int dosquare = 0, int runnum = 0 ) {
    // Physics constants for Lambda^0
    constexpr int PDG_LAMBDA = 3122;        // Use -3122 for anti-Lambda
    constexpr double MASS_LAMBDA = 1.115683; // GeV/c^2
    //constexpr int N_EVENTS = 1000;
    constexpr double CrossAngle = -0.025; // GeV/c^2
    constexpr double zZDC = 35500.; // GeV/c^2
    TCanvas *c = new TCanvas("c","c");
    // Random number generator setup
    //    std::mt19937 gen(42);
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<double> dist_p(100, 275.0);        // Momentum [GeV/c]
    std::uniform_real_distribution<double> dist_theta(0., 0.012); //Theta angle up to 12mrad
    std::uniform_real_distribution<double> dist_theta2(-0.0085, 0.0085); //Theta angle up to 8.5mrad
    std::uniform_real_distribution<double> dist_phi(0.0, 2.0 * M_PI); // Azimuthal angle [rad]


    ldist_pxpz= new TH2F("ldist_pxpz","#Lambda Distribution (raw) ;px [GeV];pz [GeV]",100,-10,10,100,75,275);
    ldist_pxpz2= new TH2F("ldist_pxpz2","#Lambda Distribution (rotated to lab);px [GeV];pz [GeV]",100,-10,10,100,75,275);
    ldist_pxpy= new TH2F("ldist_pxpy","#Lambda Distribution (raw);px [GeV];pz [GeV]",100,-10,10,100,-10,10);
    ldist_pxpy2= new TH2F("ldist_pxpy2","#Lambda Distribution (rotated to lab);px [GeV];pz [GeV]",100,-10,10,100,-10,10);

    ldist_zdc= new TH2F("ldist_zdc","#Lambda Projection to ZDC (35500);x [mm];y [mm]",100,-1350,-450,100,450,450);
    
    // Initialize HepMC3 ASCII writer
    //        HepMC3::WriterAscii writer(Form("gpfsZDCsim/lambda_single_%s.hepmc3",(dosquare==1)?"square":"polar"));
    HepMC3::WriterRootTree writer(Form("gpfsZDCsim/lambda_single_%s_%dEv_Run%d.hepmc3.tree.root",(dosquare==1)?"square":"polar",N_EVENTS,runnum));
    for (int i = 0; i < N_EVENTS; ++i) {
        HepMC3::GenEvent evt(HepMC3::Units::GEV, HepMC3::Units::MM);
        evt.set_event_number(i);

        // Sample kinematics
        double p = dist_p(gen);
        double cos_theta = cos(dist_theta(gen));
        double sin_theta = std::sqrt(1.0 - cos_theta * cos_theta);
        double phi = dist_phi(gen);

        double px = p * sin_theta * std::cos(phi);
        double py = p * sin_theta * std::sin(phi);
        double pz = p * cos_theta;

	if ( dosquare == 1){
	  pz = p * cos(dist_theta2(gen));
	  px = sin(dist_theta2(gen))*p;
	  py = sin(dist_theta2(gen))*p;
	}
        double e  = std::sqrt(p * p + MASS_LAMBDA * MASS_LAMBDA);

        double pxprime = px * cos(CrossAngle) + pz*sin(CrossAngle); 
	double pzprime = pz * cos(CrossAngle) - px*sin(CrossAngle); 


	double x = zZDC *pxprime /pzprime;
	double y = zZDC *py /pzprime;


	ldist_pxpz->Fill(px,pz);
	ldist_pxpz2->Fill(pxprime,pzprime);
	ldist_pxpy->Fill(px,py);
	ldist_pxpy2->Fill(pxprime,py);
	ldist_zdc->Fill(x,y);

	// Create primary production vertex at origin (0, 0, 0, 0)
        auto vtx = std::make_shared<HepMC3::GenVertex>(HepMC3::FourVector(0.0, 0.0, 0.0, 0.0));
        evt.add_vertex(vtx);

        // Create beam placeholder (required by some detector simulations like Geant4/DD4hep)
	auto beam = std::make_shared<HepMC3::GenParticle>(HepMC3::FourVector(0.0, 0.0, 0.0, 0.0), 0, 4
							  );
        vtx->add_particle_in(beam);

        // Create outgoing final-state Lambda particle (status = 1)
        auto lambda = std::make_shared<HepMC3::GenParticle>(
            HepMC3::FourVector(pxprime, py, pzprime, e), PDG_LAMBDA, 1
        );
        lambda->set_generated_mass(MASS_LAMBDA);
        vtx->add_particle_out(lambda);

        // Write event to file
        writer.write_event(evt);
    }

    writer.close();
    std::cout << "Generated " << N_EVENTS << " Lambda events in lambda_single.hepmc3\n";

    //    ldist->Draw("Box");

    ldist_pxpz->Draw();
    c->Print("pxpzorig.png");    
    ldist_pxpz2->Draw();
    c->Print("pxpzrot.png");
    ldist_pxpy->Draw();
    c->Print("pxpyorig.png");
    ldist_pxpy2->Draw();
    c->Print("pxpyrot.png");
    ldist_zdc->Draw();
    c->Print("zdchits.png");

    
    return 0;
}
