//! Tiny hand-authored fixture, not pretrained weights or a text generator.
use mesh_engine::{
    Tensor,
    gated::{GatedExpert, RoutingNormalization, route},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = [1_f32];
    let router = Tensor::new(3, 1, vec![1., 0., -1.])?;
    let routes = route(
        &router,
        &input,
        2,
        RoutingNormalization::SelectedSoftmax,
        1024,
    )?;
    let experts = [1_f32, 2., 3.].map(|scale| {
        GatedExpert::new(
            Tensor::new(1, 1, vec![1.]).unwrap(),
            Tensor::new(1, 1, vec![scale]).unwrap(),
            Tensor::new(1, 1, vec![1.]).unwrap(),
        )
        .unwrap()
    });
    let mut output = 0_f32;
    for route in &routes {
        output += route.weight * experts[route.expert].execute(&input, 12)?[0];
    }
    let p = 1_f64.exp() / (1_f64.exp() + 1.);
    let expected = (p + 2. * (1. - p)) / (1. + (-1_f64).exp());
    let error = (output as f64 - expected).abs();
    if error > 1e-6 {
        return Err("gated oracle mismatch".into());
    }
    println!(
        "{{\"fixture\":\"hand-authored-swiglu-v1\",\"selected\":[{},{}],\"output\":{output},\"absolute_error\":{error},\"pretrained\":false}}",
        routes[0].expert, routes[1].expert
    );
    Ok(())
}
