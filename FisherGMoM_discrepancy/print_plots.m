
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% GMM
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
out1 = validate_fisher_gmom_identity_gmm('K',3,'d',3,'L',1,'make_plots',false);
out2 = validate_fisher_gmom_identity_gmm('K',3,'d',3,'L',2,'make_plots',false);
out3 = validate_fisher_gmom_identity_gmm('K',3,'d',3,'L',3,'make_plots',false);
out4 = validate_fisher_gmom_identity_gmm('K',3,'d',3,'L',4,'make_plots',false);

plot_fisher_gmom_runs_snr(out1, out2, out3, out4);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Permutation group
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

out1 = validate_fisher_gmom_identity_permutation_group('d',3,'L',1,'make_plots',false);
out2 = validate_fisher_gmom_identity_permutation_group('d',3,'L',2,'make_plots',false);
out3 = validate_fisher_gmom_identity_permutation_group('d',3,'L',3,'make_plots',false);
out4 = validate_fisher_gmom_identity_permutation_group('d',3,'L',4,'make_plots',false);

plot_fisher_gmom_runs_snr(out1, out2, out3, out4);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% MRA
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

out1 = validate_fisher_gmom_identity_mra('d',3,'L',1,'make_plots',false);
out2 = validate_fisher_gmom_identity_mra('d',3,'L',2,'make_plots',false);
out3 = validate_fisher_gmom_identity_mra('d',3,'L',3,'make_plots',false);
out4 = validate_fisher_gmom_identity_mra('d',3,'L',4,'make_plots',false);

plot_fisher_gmom_runs_snr(out1, out2, out3, out4);


