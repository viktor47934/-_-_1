#include "vector.cuh"
#include <Eigen/Dense>
#include <gtest/gtest.h>
class Addition: public testing::TestWithParam<int>{};
TEST_P(Addition, MatchesEigen){
 int n=GetParam(); Eigen::VectorXf a=Eigen::VectorXf::Random(n),b=Eigen::VectorXf::Random(n), expected=a+b,actual(n);
 Vector<float> x(n),y(n); x.data().copy_from_host(a.data()); y.data().copy_from_host(b.data());
 auto z=x+y; z.data().copy_to_host(actual.data());
 EXPECT_TRUE(actual.isApprox(expected,1e-6f)); EXPECT_LE((actual-expected).cwiseAbs().maxCoeff(),1e-6f);
}
INSTANTIATE_TEST_SUITE_P(Sizes,Addition,testing::Values(1,2,3,127,128,129,512,1024,1029));
TEST(Vector, EmptyAndMismatch){Vector<float> a(0),b(1); EXPECT_EQ((a+a).size(),0u); EXPECT_THROW(a+b,std::invalid_argument);}
TEST(Data, CopyMove){float x=3,y=0; Data<float> a(1); a.copy_from_host(&x); Data<float> b=a; Data<float> c(std::move(b)); EXPECT_EQ(b.size(),0u); c.copy_to_host(&y); EXPECT_EQ(y,x); Data<float> d(0); d=c; d.copy_to_host(&y); EXPECT_EQ(y,x); b=std::move(d); EXPECT_EQ(d.size(),0u);}
TEST(Vector, SharedOwnership){Vector<float> a(1); auto b=a; EXPECT_EQ(a.data().data(),b.data().data()); EXPECT_NE(&a.view(),&b.view());}
int main (int argc, char** argv)
{
	::testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}