"""Run CESS 2D slitless research commands: python -m cess.slitless2d --help."""
import argparse
import json


def main():
    parser = argparse.ArgumentParser(description='CESS 2D slitless modeling, kinematics recovery, and CCD simulation')
    sub = parser.add_subparsers(dest='command', required=True)
    render = sub.add_parser('render', help='Render configured single source or pointing/CCD scene (JSON)')
    render.add_argument('config')
    render.add_argument('--output', required=True, help='New output directory; never overwritten')
    generate = sub.add_parser('generate', help='Generate public experiment data and separate private truth')
    generate.add_argument('config'); generate.add_argument('--output', required=True)
    recover = sub.add_parser('recover', help='Fit using only a public experiment directory')
    recover.add_argument('--public', required=True); recover.add_argument('--output', required=True)
    score = sub.add_parser('score', help='Compare frozen recovery with truth and calibrate null thresholds')
    score.add_argument('--truth', required=True); score.add_argument('--recovery', required=True); score.add_argument('--output', required=True)

    # High-level CSST v3.0 multi-order parametric simulator CLI
    mo = sub.add_parser('multiorder', help='Simulate a parametric rotating galaxy across orders 0..+3 (csst_msc_v3 / cess_v09)')
    mo.add_argument('--band', default='GI', choices=['GU', 'GV', 'GI'])
    mo.add_argument('--preset', default='csst_msc_v3', choices=['csst_msc_v3', 'cess_v09', 'sls_legacy'])
    mo.add_argument('--orders', default='0,1,2,3', help='Comma-separated diffraction orders, e.g. 0,1,2,3,-1,-2')
    mo.add_argument('--ab-mag', type=float, default=18.5)
    mo.add_argument('--redshift', type=float, default=0.20)
    mo.add_argument('--re-arcsec', type=float, default=0.60)
    mo.add_argument('--pa-deg', type=float, default=90.0)
    mo.add_argument('--vmax', type=float, default=200.0)
    mo.add_argument('--line-complex', default='Halpha_NII', choices=['Halpha', 'Halpha_NII', 'OIII_Hbeta', 'OII'])
    mo.add_argument('--rest-ew', type=float, default=100.0)
    mo.add_argument('--output', required=True, help='Output FITS file path')

    args = parser.parse_args()
    if args.command == 'render':
        from .configuration import run_render
        print(json.dumps(run_render(args.config, args.output), indent=2))
    elif args.command == 'generate':
        from .experiment import generate_experiment
        print(json.dumps(generate_experiment(args.config, args.output), indent=2))
    elif args.command == 'recover':
        from .experiment import recover_experiment
        print(json.dumps(recover_experiment(args.public, args.output), indent=2))
    elif args.command == 'score':
        from .experiment import score_experiment
        print(json.dumps(score_experiment(args.truth, args.recovery, args.output), indent=2))
    elif args.command == 'multiorder':
        from .presets import simulate_parametric_galaxy
        from .observation import write_observation
        orders = tuple(int(x) for x in args.orders.split(',') if x.strip())
        scene, ord_imgs, prov, _ = simulate_parametric_galaxy(
            band=args.band, preset=args.preset, orders=orders,
            ab_mag=args.ab_mag, redshift=args.redshift, re_arcsec=args.re_arcsec,
            pa_deg=args.pa_deg, vmax_km_s=args.vmax,
            line_complex=args.line_complex, rest_ew_A=args.rest_ew,
        )
        write_observation(args.output, scene, ord_imgs, prov)
        print(json.dumps({
            'output': args.output, 'band': args.band, 'preset': args.preset,
            'orders': list(orders),
            'order_electrons': {str(k): float(v.sum()) for k, v in ord_imgs.items()},
        }, indent=2))


if __name__ == '__main__':
    main()
